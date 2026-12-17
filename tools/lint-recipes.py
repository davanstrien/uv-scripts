#!/usr/bin/env python3
"""Ruff-style static & optional type/dry-run validator for uv-scripts HF Jobs recipes.

Zero third-party dependencies (Python 3.11+ stdlib). Uses `tools/recipe_parser.py`
to parse each recipe once via `ast` + `tokenize` + strict PEP 723 TOML.

Rules:
  UVJ001 [error] Missing/invalid PEP 723 `# /// script` header; [warn] missing `[tool.hf-jobs]`
  UVJ002 [error] Unknown `[tool.hf-jobs]` key or invalid flavor/type; [warn] missing `timeout` or low-availability flavor without `scheduling_timeout`
  UVJ003 [error] Script CLI flag collides with `hf jobs uv run` options (e.g. --timeout, --dry-run, --json, --flavor)
  UVJ004 [error] Hub-repo-writing script missing `--private`; [warn] missing fail-closed repo-info privacy verification
  UVJ005 [warn]  Missing bounded smoke-test flag (--max-samples / --limit / --max-files / --max-minutes / --sample / --max-videos)
  UVJ006 [warn]  `saturate` script allows versions < 0.3.7, missing `--retry-errors`, or missing `read_output()` call
  UVJ007 [error] Script uses `vllm`/`sglang` (import, dep, or `Engine(engine=...)`) without nonempty `[tool.hf-jobs].image`
  UVJ008 [warn]  `--enforce-eager` on OCR or <2B scripts (measured 3.4x decode slowdown)
  UVJ009 [error] `--typecheck` (`ty` / `uv`) failure
  UVJ010 [error] Offline `hf jobs uv run --dry-run` failure (`--dry-run`)
  UVJ011 [warn]  Provenance stamp uses raw `ACCELERATOR` as `--flavor` or claims HF Jobs without gating on `HF_JOB_ID`

Frozen recipes (`[tool.uv-scripts] maintenance = "frozen"`) are skipped by default
(pass `--include-frozen` to lint them). Per-file suppression comment: `# uvj: ignore=UVJ004,UVJ005`
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from recipe_parser import (  # noqa: E402
    ParsedRecipe,
    is_recipe_path,
    list_all_recipe_paths,
    parse_recipe,
)

VALID_FLAVORS = frozenset(
    {
        "cpu-basic",
        "cpu-upgrade",
        "cpu-performance",
        "cpu-xl",
        "t4-small",
        "t4-medium",
        "l4x1",
        "l4x4",
        "l40sx1",
        "l40sx4",
        "l40sx8",
        "a10g-small",
        "a10g-large",
        "a10g-largex2",
        "a10g-largex4",
        "a100-large",
        "a100x4",
        "a100x8",
        "h200",
        "h200x2",
        "h200x4",
        "h200x8",
        "rtx-pro-6000",
        "rtx-pro-6000x2",
        "rtx-pro-6000x4",
        "rtx-pro-6000x8",
    }
)

FREQUENTLY_LOW_FLAVORS = frozenset({"l4x1", "l4x4", "l40sx1", "rtx-pro-6000", "a10g-large"})

VALID_HF_JOBS_KEYS = frozenset(
    {
        "image",
        "flavor",
        "python",
        "timeout",
        "scheduling_timeout",
        "name",
        "namespace",
        "env",
        "secrets",
        "labels",
        "volumes",
        "network_group",
        "network_aliases",
    }
)

# Verified against `hf jobs uv run --help` on huggingface_hub / hf CLI v2.7.0.
HF_UV_RESERVED_FLAGS = frozenset(
    {
        "--image",
        "--flavor",
        "--env",
        "-e",
        "--secrets",
        "-s",
        "--name",
        "--label",
        "-l",
        "--volume",
        "-v",
        "--env-file",
        "--secrets-file",
        "--timeout",
        "--scheduling-timeout",
        "--attempts",
        "--detach",
        "-d",
        "--dry-run",
        "--expose",
        "--expose-public",
        "--ssh",
        "--network-group",
        "--network-alias",
        "--resource-group-id",
        "--namespace",
        "--with",
        "--python",
        "-p",
        "--format",
        "--json",
        "--quiet",
        "-q",
        "--token",
    }
)

SMOKE_FLAGS = frozenset(
    {
        "--max-samples",
        "--limit",
        "--max-files",
        "--max-minutes",
        "--num-samples",
        "--max-clips",
        "--max-videos",
        "--max-pages",
        "--sample",
    }
)

HEAVY_NATIVE_DEPS = frozenset({"torch", "vllm", "sglang", "flash-attn", "flashinfer", "xformers"})
MIN_SATURATE_VERSION = (0, 3, 7)


@dataclass
class Diagnostic:
    path: str
    code: str
    severity: str  # "error" | "warn"
    message: str
    line: int = 1


def dep_base_names(deps: list[str]) -> set[str]:
    return {re.split(r"[<>=!~;\[\s@]", d)[0].strip().lower() for d in deps if d.strip()}


def _parse_ver_tuple(raw: str) -> tuple[int, int, int] | None:
    parts = [int(p) for p in re.findall(r"\d+", raw)[:3]]
    if not parts:
        return None
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def saturate_spec_allows_below_min(spec: str, minimum: tuple[int, int, int] = MIN_SATURATE_VERSION) -> bool:
    """Evaluate the intersection of PEP 440 specifier clauses for `saturate`.

    Returns True if the intersected constraint set permits versions below `minimum`
    or excludes `minimum` via an upper cap (e.g. `<0.3.7`).
    """
    body = spec.split(";", 1)[0]
    body = re.sub(r"^[A-Za-z0-9_.-]+(?:\[[^\]]*\])?", "", body).strip()
    if not body:
        return False  # unpinned resolves latest

    clauses = [c.strip() for c in body.split(",") if c.strip()]
    lower: tuple[int, int, int] | None = None
    lower_inclusive = True
    upper_blocks_min = False
    has_pin_or_floor = False

    for clause in clauses:
        m = re.match(r"^(===|==|~=|>=|<=|>|<|!=)\s*([0-9][0-9A-Za-z.*_-]*)$", clause)
        if not m:
            continue
        op, ver_str = m.group(1), m.group(2)
        ver = _parse_ver_tuple(ver_str)
        if ver is None:
            continue
        if op in ("==", "===", "~="):
            has_pin_or_floor = True
            if lower is None or ver > lower or (ver == lower and not lower_inclusive):
                lower = ver
                lower_inclusive = True
            if ver < minimum and op in ("==", "==="):
                upper_blocks_min = True
        elif op == ">=":
            has_pin_or_floor = True
            if lower is None or ver > lower:
                lower = ver
                lower_inclusive = True
        elif op == ">":
            has_pin_or_floor = True
            if lower is None or ver >= lower:
                lower = ver
                lower_inclusive = False
        elif op == "<":
            if ver <= minimum:
                upper_blocks_min = True
        elif op == "<=":
            if ver < minimum:
                upper_blocks_min = True
            elif not has_pin_or_floor:
                # Alone (e.g. `<=0.3.7`), still allows versions below minimum unless paired with a floor.
                pass

    if upper_blocks_min:
        return True
    if not has_pin_or_floor or lower is None:
        return any(c.startswith(("<", "<=")) for c in clauses)
    if lower_inclusive:
        return lower < minimum
    return lower < minimum


def lint_parsed(
    parsed: ParsedRecipe,
    *,
    dry_run: bool = False,
    include_frozen: bool = False,
) -> tuple[list[Diagnostic], bool]:
    """Apply rules UVJ001–UVJ011 over a single `ParsedRecipe`."""
    diags: list[Diagnostic] = []

    def add(code: str, severity: str, message: str, line: int = 1) -> None:
        if code not in parsed.ignores:
            diags.append(Diagnostic(path=parsed.rel_path, code=code, severity=severity, message=message, line=line))

    if parsed.syntax_error is not None:
        lineno, msg = parsed.syntax_error
        add("UVJ001", "error", f"syntax error: {msg}", lineno)
        return diags, False

    hdr = parsed.header
    if not include_frozen and hdr.uv_scripts.get("maintenance") == "frozen":
        return [], True

    # UVJ001 & UVJ002: PEP 723 + [tool.hf-jobs]
    for err in hdr.errors:
        add("UVJ001", "error", err)

    hf_jobs = hdr.hf_jobs
    valid_image = ""
    if hdr.raw is not None:
        if not hf_jobs and not parsed.is_local_launcher:
            add("UVJ001", "warn", "missing `[tool.hf-jobs]` launch defaults table")
        elif hf_jobs:
            unknown = sorted(set(hf_jobs) - VALID_HF_JOBS_KEYS)
            if unknown:
                add("UVJ002", "error", f"unknown `[tool.hf-jobs]` key(s): {', '.join(unknown)}")

            flavor = hf_jobs.get("flavor")
            if flavor is not None:
                if not isinstance(flavor, str):
                    add("UVJ002", "error", f"`[tool.hf-jobs].flavor` must be a string, got {type(flavor).__name__}")
                elif flavor not in VALID_FLAVORS:
                    add("UVJ002", "error", f"invalid `[tool.hf-jobs].flavor`: {flavor!r}")
                elif flavor in FREQUENTLY_LOW_FLAVORS and "scheduling_timeout" not in hf_jobs:
                    add(
                        "UVJ002",
                        "warn",
                        f"flavor `{flavor}` is frequently low-availability; prefer `a10g-small`/`a100-large`/`h200` or set `scheduling_timeout`",
                    )

            image = hf_jobs.get("image")
            if image is not None:
                if not isinstance(image, str) or not image.strip():
                    add("UVJ002", "error", "`[tool.hf-jobs].image` must be a nonempty string")
                else:
                    valid_image = image.strip()

            if "timeout" not in hf_jobs:
                add("UVJ002", "warn", "`[tool.hf-jobs]` omits explicit `timeout` (defaults to 30m)")

    # UVJ003: CLI flag collisions with `hf jobs uv run` (AST-only, exempt local launchers)
    flag_names = set(parsed.cli_flags)
    if not parsed.is_local_launcher:
        for fl, lineno in sorted(parsed.cli_flags.items()):
            if fl in HF_UV_RESERVED_FLAGS:
                add(
                    "UVJ003",
                    "error",
                    f"script flag `{fl}` collides with `hf jobs uv run` (CLI steals it unless callers pass `--`)",
                    lineno,
                )

    # UVJ004: Privacy contract for Hub repository writers (AST calls & hf://datasets/ outputs; buckets distinct)
    if parsed.repo_writes and not parsed.is_local_launcher:
        if "--private" not in flag_names:
            add("UVJ004", "error", "Hub-writing script does not expose `--private`")
        elif not parsed.private_verified:
            add(
                "UVJ004",
                "warn",
                "exposes `--private` without fail-closed repo-info `.private` verification after repo creation",
            )

    # UVJ005: Bounded smoke-test flag (AST CLI flags only)
    if not parsed.is_local_launcher and not (flag_names & SMOKE_FLAGS):
        add(
            "UVJ005",
            "warn",
            "no bounded smoke flag found (--max-samples / --limit / --max-files / --max-minutes / --sample / --max-videos)",
        )

    # UVJ006: saturate contract
    dep_names = dep_base_names(hdr.dependencies)
    sat_deps = [d for d in hdr.dependencies if re.split(r"[<>=!~;\[\s@]", d)[0].strip().lower() == "saturate"]
    if "saturate" in parsed.imports or sat_deps:
        for spec in sat_deps:
            if saturate_spec_allows_below_min(spec):
                add(
                    "UVJ006",
                    "warn",
                    f"`{spec}` allows `saturate<0.3.7` (misses PyArrow exit-hang fix #50482 and agent diagnostics)",
                )
        if "--retry-errors" not in flag_names and not parsed.retry_errors_kwarg:
            add("UVJ006", "warn", "`saturate` script does not expose `--retry-errors`")
        if not parsed.read_output_called:
            add("UVJ006", "warn", "`saturate` script does not call `read_output()` healing reader")

    # UVJ007: vLLM/SGLang scripts (imports, deps, or saturate Engine backend) must declare nonempty image
    uses_engine = bool({"vllm", "sglang"} & (parsed.imports | dep_names | parsed.engine_backends))
    if uses_engine and not valid_image:
        add(
            "UVJ007",
            "error",
            "script uses `vllm`/`sglang` without a nonempty `[tool.hf-jobs].image` (forces slow pip build on stock uv image)",
        )

    # UVJ008: --enforce-eager warning on OCR or <2B scripts (executable AST only)
    if parsed.enforce_eager_used and (parsed.rel_path.startswith("ocr/") or parsed.small_model_detected):
        add(
            "UVJ008",
            "warn",
            "`--enforce-eager` on OCR/<2B models slowed LightOnOCR-3-0.8B 3.4x even on 7-page smokes",
        )

    # UVJ011: AGENTS.md provenance stamp checks
    if parsed.stamp_uses_raw_accelerator:
        add(
            "UVJ011",
            "warn",
            "provenance stamp appears to use raw `ACCELERATOR` instead of `HF_JOB_FLAVOR` (see AGENTS.md)",
        )
    if parsed.stamp_unconditional_jobs_claim:
        add(
            "UVJ011",
            "warn",
            "provenance stamp claims HF Jobs unconditionally instead of gating on `HF_JOB_ID` (see AGENTS.md)",
        )

    # UVJ010: optional offline `hf jobs uv run --dry-run`
    if dry_run and not parsed.is_local_launcher:
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            HF_TOKEN="offline-placeholder",
            NO_COLOR="1",
            HF_HUB_DISABLE_TELEMETRY="1",
        )
        try:
            res = subprocess.run(
                ["hf", "jobs", "uv", "run", "--dry-run", str(parsed.path)],
                env=env,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            add("UVJ010", "error", "`hf` CLI not found on PATH; cannot run `--dry-run` check")
        else:
            if res.returncode != 0:
                lines = (res.stderr or res.stdout).strip().splitlines()
                err_msg = lines[-1] if lines else "dry-run failed"
                add("UVJ010", "error", f"`hf jobs uv run --dry-run` failed: {err_msg}")

    return diags, False


def lint_script(
    path: Path,
    *,
    root: Path,
    dry_run: bool = False,
    include_frozen: bool = False,
) -> tuple[list[Diagnostic], bool]:
    return lint_parsed(
        parse_recipe(path, root=root),
        dry_run=dry_run,
        include_frozen=include_frozen,
    )


def run_typecheck(parsed: ParsedRecipe, *, exclude_newer: str | None = None) -> tuple[list[Diagnostic], dict]:
    """Run `ty` on an already-parsed recipe without crashing on missing tools or syntax errors."""
    if parsed.syntax_error is not None:
        return [], {"path": parsed.rel_path, "mode": "skipped-syntax-error", "rc": 1}

    def _emit_err(message: str) -> list[Diagnostic]:
        if "UVJ009" in parsed.ignores:
            return []
        return [Diagnostic(parsed.rel_path, "UVJ009", "error", message)]

    hdr = parsed.header
    dep_names = dep_base_names(hdr.dependencies)
    raw_img = hdr.hf_jobs.get("image")
    img = raw_img.strip() if isinstance(raw_img, str) and raw_img.strip() else ""
    needs_container_env = bool(
        (HEAVY_NATIVE_DEPS & (dep_names | parsed.imports))
        or (img and ({"vllm", "sglang", "torch", "transformers"} & parsed.imports) - dep_names)
    )

    if needs_container_env:
        try:
            res = subprocess.run(
                ["uvx", "ty", "check", "--ignore", "import-not-found", str(parsed.path)],
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            return _emit_err("`uvx` not found on PATH; cannot run `--typecheck`"), {
                "path": parsed.rel_path,
                "mode": "container-local",
                "rc": 1,
            }
        diags = _emit_err(f"`ty check --ignore import-not-found` reported errors (rc={res.returncode})") if res.returncode != 0 else []
        info = {
            "path": parsed.rel_path,
            "mode": "container-local",
            "rc": res.returncode,
            "output": (res.stdout + res.stderr).strip(),
            "note": (
                "Local check ignores container/CUDA imports. For full in-image type checking, copy only this "
                "script into an empty temp directory before mounting it into a cpu-basic HF Job on the declared image."
            ),
        }
        return diags, info

    sync_cmd = ["uv", "sync", "--script", str(parsed.path)]
    if exclude_newer:
        sync_cmd.extend(["--exclude-newer", exclude_newer])
    try:
        sres = subprocess.run(sync_cmd, capture_output=True, text=True)
        if sres.returncode != 0:
            lines = (sres.stderr or sres.stdout).strip().splitlines()
            err = lines[-1] if lines else "uv sync failed"
            return _emit_err(f"`uv sync --script` failed: {err}"), {
                "path": parsed.rel_path,
                "mode": "pep723-uv",
                "rc": sres.returncode,
                "output": (sres.stderr or sres.stdout).strip(),
            }
        fres = subprocess.run(
            ["uv", "python", "find", "--script", str(parsed.path)],
            capture_output=True,
            text=True,
        )
        if fres.returncode != 0 or not fres.stdout.strip():
            err = (fres.stderr or fres.stdout).strip() or "no interpreter found"
            return _emit_err(f"`uv python find --script` failed: {err}"), {
                "path": parsed.rel_path,
                "mode": "pep723-uv",
                "rc": 1,
                "output": err,
            }
        py_path = fres.stdout.strip()
        tres = subprocess.run(
            ["uvx", "ty", "check", "--python", py_path, str(parsed.path)],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        tool_name = exc.filename or "uv/uvx"
        return _emit_err(f"`{tool_name}` not found on PATH; cannot run `--typecheck`"), {
            "path": parsed.rel_path,
            "mode": "pep723-uv",
            "rc": 1,
        }

    diags = _emit_err(f"`ty check` reported errors (rc={tres.returncode})") if tres.returncode != 0 else []
    info = {
        "path": parsed.rel_path,
        "mode": "pep723-uv",
        "python": py_path,
        "rc": tres.returncode,
        "output": (tres.stdout + tres.stderr).strip(),
    }
    return diags, info


def _parse_git_name_status_z(raw: bytes) -> list[str]:
    """Parse `git diff --name-status -z --diff-filter=AMR` bytes into destination paths."""
    tokens = [t.decode("utf-8", errors="surrogateescape") for t in raw.split(b"\x00") if t]
    paths: list[str] = []
    i = 0
    while i < len(tokens):
        status = tokens[i]
        i += 1
        if status.startswith(("R", "C")):
            if i + 1 < len(tokens):
                paths.append(tokens[i + 1])
            i += 2
        else:
            if i < len(tokens):
                paths.append(tokens[i])
            i += 1
    return paths


def discover_scripts(targets: list[str], *, root: Path, base: str | None) -> list[Path]:
    if base is not None:
        if not base.strip():
            raise ValueError("`--base` requires a nonempty git ref")
        diff_range = f"{base}...HEAD" if base != "WORKTREE" else "HEAD"
        try:
            raw = subprocess.check_output(
                ["git", "-C", str(root), "diff", "--name-status", "-z", "--diff-filter=AMR", diff_range],
                stderr=subprocess.PIPE,
            )
            rel_paths = _parse_git_name_status_z(raw)
            if base == "WORKTREE":
                untracked = subprocess.check_output(
                    ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "-z"],
                    stderr=subprocess.PIPE,
                )
                rel_paths.extend(t.decode("utf-8", errors="surrogateescape") for t in untracked.split(b"\x00") if t)
        except FileNotFoundError as exc:
            raise RuntimeError("`git` not found on PATH; cannot discover changed scripts") from exc
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git diff failed for {diff_range!r}: {detail or exc}") from exc
        return sorted({root / rp for rp in rel_paths if is_recipe_path(root / rp, root)})
    if targets:
        out_paths: list[Path] = []
        for t in targets:
            p = Path(t)
            if not p.is_absolute():
                p = root / p
            if p.is_dir():
                out_paths.extend(sorted(p.rglob("*.py")))
            elif p.is_file():
                out_paths.append(p)
        return sorted(set(out_paths))
    return list_all_recipe_paths(root)


def main(argv: list[str] | None = None, *, root: Path = ROOT) -> int:
    ap = argparse.ArgumentParser(description="Ruff-style validator for uv-scripts HF Jobs recipes.")
    ap.add_argument("paths", nargs="*", help="Files or directories to check (default: all recipe folders)")
    ap.add_argument("--changed", action="store_true", help="Check uncommitted modified, renamed, and untracked recipes")
    ap.add_argument("--base", help="Check recipes added/modified/renamed relative to <git-ref>...HEAD (for PR CI)")
    ap.add_argument("--include-frozen", action="store_true", help="Also lint recipes marked maintenance='frozen'")
    ap.add_argument("--dry-run", action="store_true", help="Also run offline `hf jobs uv run --dry-run` on each script")
    ap.add_argument("--typecheck", action="store_true", help="Also run `ty` via `uv sync --script` (or local --ignore import-not-found)")
    ap.add_argument("--json", action="store_true", help="Emit one JSON document")
    ap.add_argument("--summary", action="store_true", help="Print compact rule-count summary instead of every line")
    ap.add_argument("--strict", action="store_true", help="Fail on warnings as well as errors")
    args = ap.parse_args(argv)

    if args.changed and args.base is not None:
        print("Error: --changed and --base cannot be used together", file=sys.stderr)
        return 2
    if (args.changed or args.base is not None) and args.paths:
        print("Error: positional paths cannot be combined with --changed or --base", file=sys.stderr)
        return 2

    base = "WORKTREE" if args.changed else args.base
    try:
        scripts = discover_scripts(args.paths, root=root, base=base)
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    all_diags: list[Diagnostic] = []
    typecheck_reports: list[dict] = []
    skipped_frozen = 0

    for sc in scripts:
        parsed = parse_recipe(sc, root=root)
        diags, was_frozen = lint_parsed(parsed, dry_run=args.dry_run, include_frozen=args.include_frozen)
        if was_frozen:
            skipped_frozen += 1
            continue
        all_diags.extend(diags)
        if args.typecheck:
            tc_diags, tc_info = run_typecheck(parsed)
            all_diags.extend(tc_diags)
            typecheck_reports.append(tc_info)

    errors = [d for d in all_diags if d.severity == "error"]
    warns = [d for d in all_diags if d.severity == "warn"]
    checked = len(scripts) - skipped_frozen

    if args.json:
        payload: dict = {
            "scripts_checked": checked,
            "skipped_frozen": skipped_frozen,
            "errors": len(errors),
            "warnings": len(warns),
            "by_code": dict(Counter(d.code for d in all_diags)),
            "diagnostics": [asdict(d) for d in all_diags],
        }
        if args.typecheck:
            payload["typecheck"] = typecheck_reports
        print(json.dumps(payload, indent=2))
    elif args.summary:
        by_code = Counter((d.code, d.severity) for d in all_diags)
        print(f"Checked {checked} scripts ({skipped_frozen} frozen skipped): {len(errors)} errors, {len(warns)} warnings")
        for (code, sev), cnt in sorted(by_code.items()):
            print(f"  {code} [{sev:5s}]: {cnt:3d}")
    else:
        for d in all_diags:
            print(f"{d.path}:{d.line}: {d.code} [{d.severity}] {d.message}")
        for tc in typecheck_reports:
            print(f"\n[ty {tc['mode']}] {tc['path']} (rc={tc['rc']})")
            if tc.get("output"):
                print(tc["output"])
            if tc.get("note"):
                print(f"  Note: {tc['note']}")
        print(
            f"\nChecked {checked} scripts ({skipped_frozen} frozen skipped): {len(errors)} errors, {len(warns)} warnings",
            file=sys.stderr,
        )

    if errors or (args.strict and warns):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
