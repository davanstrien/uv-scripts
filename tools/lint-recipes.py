#!/usr/bin/env python3
"""Deterministic recipe validator for `uv-scripts` HF Jobs recipes.

Rules:
  UVJ001 [error/warn] PEP 723 & `[tool.hf-jobs]` schema (exact `hf` v2.7.0 keys, value types, and valid flavors)
  UVJ002 [error/warn] `[tool.hf-jobs].image` nonempty string; prefer `cr.hf.co/vllm/vllm` over `vllm/vllm-openai`
  UVJ003 [error]      CLI flag collides with `hf jobs uv run` (`hf` CLI v2.7.0)
  UVJ005 [warn]       No bounded smoke-run flag (`--max-samples`, `--limit`, `--max-files`, `--max-minutes`, `--sample`, `--max-videos`, ...)
  UVJ007 [error]      `vllm`/`sglang` engine without a prebuilt `[tool.hf-jobs].image`
  UVJ009 [error]      (`--typecheck`) `ty` check failure
  UVJ010 [error]      (`--dry-run`) `hf jobs uv run --dry-run` failure

Recipes marked `[tool.uv-scripts] maintenance = "frozen"` are skipped by default
(override with `--include-frozen`). Inline suppression via real comments only:
`# uvj: ignore=UVJ003`.

Usage:
  python3 tools/lint-recipes.py ocr/lighton-ocr3-saturate.py
  python3 tools/lint-recipes.py --changed
  python3 tools/lint-recipes.py --base origin/main
  python3 tools/lint-recipes.py --summary
  python3 tools/lint-recipes.py --dry-run --typecheck ocr/tesseract-ocr.py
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

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from recipe_parser import (  # noqa: E402
    ENGINE_PKG_NAMES,
    ParsedRecipe,
    is_recipe_path,
    list_all_recipe_paths,
    parse_recipe,
)

ROOT = TOOLS_DIR.parent

VALID_FLAVORS = frozenset(
    {
        "cpu-basic",
        "cpu-upgrade",
        "cpu-performance",
        "cpu-xl",
        "zero-a10g",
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
        "b200",
        "b200x2",
        "b200x4",
        "b200x8",
        "sprx8",
    }
)

# Verified against `huggingface_hub.cli._uv_script_header.UvScriptHeader` in `hf` CLI v2.7.0.
HF_JOBS_STR_KEYS = frozenset({"image", "flavor", "python", "name", "namespace", "network_group"})
HF_JOBS_STR_LIST_KEYS = frozenset({"secrets", "volumes", "network_aliases"})
HF_JOBS_STR_TABLE_KEYS = frozenset({"env", "labels"})
VALID_HF_JOBS_KEYS = HF_JOBS_STR_KEYS | HF_JOBS_STR_LIST_KEYS | HF_JOBS_STR_TABLE_KEYS | frozenset({"timeout"})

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
        "--sample",
        "--max-rows",
        "--max-items",
        "--max-images",
        "--max-pages",
        "--max-videos",
    }
)

HEAVY_GPU_PACKAGES = frozenset({"vllm", "sglang", "flash-attn", "deepspeed", "xformers", "torch"})
TY_SPEC = "ty==1.4.0"


@dataclass
class Diagnostic:
    path: str
    line: int
    code: str
    severity: str  # "error" | "warn"
    message: str


def _emit(
    diags: list[Diagnostic],
    parsed: ParsedRecipe,
    *,
    line: int,
    code: str,
    severity: str,
    message: str,
) -> None:
    if parsed.is_ignored(code, line):
        return
    diags.append(Diagnostic(parsed.rel_path, line, code, severity, message))


def lint_parsed(
    parsed: ParsedRecipe,
    *,
    dry_run: bool = False,
    include_frozen: bool = False,
) -> tuple[list[Diagnostic], bool]:
    """Run deterministic rules against a parsed recipe. Returns (diagnostics, skipped_frozen)."""
    if parsed.is_frozen and not include_frozen:
        return [], True

    diags: list[Diagnostic] = []

    if parsed.syntax_error is not None:
        lineno, msg = parsed.syntax_error
        _emit(diags, parsed, line=lineno, code="UVJ001", severity="error", message=f"Python syntax error: {msg}")
        return diags, False

    hdr = parsed.header
    for lineno, err in hdr.errors:
        _emit(diags, parsed, line=lineno, code="UVJ001", severity="error", message=err)

    hf_jobs = hdr.hf_jobs
    hline = hdr.block_start_line

    # UVJ001: `[tool.hf-jobs]` schema (matches `huggingface_hub.cli._uv_script_header.UvScriptHeader`)
    if not hf_jobs and not parsed.is_local_launcher:
        _emit(diags, parsed, line=hline, code="UVJ001", severity="warn", message="missing `[tool.hf-jobs]` launch defaults table")
    elif hf_jobs:
        unknown = sorted(k for k in hf_jobs if k not in VALID_HF_JOBS_KEYS)
        if unknown:
            _emit(diags, parsed, line=hline, code="UVJ001", severity="error", message=f"unknown `[tool.hf-jobs]` key(s): {', '.join(unknown)}")
        for k in sorted(HF_JOBS_STR_KEYS - {"image", "flavor"}):
            if k in hf_jobs and not isinstance(hf_jobs[k], str):
                _emit(diags, parsed, line=hline, code="UVJ001", severity="error", message=f"`[tool.hf-jobs].{k}` must be a string")
        if "timeout" in hf_jobs:
            tval = hf_jobs["timeout"]
            if isinstance(tval, bool) or not isinstance(tval, (str, int)):
                _emit(
                    diags,
                    parsed,
                    line=hline,
                    code="UVJ001",
                    severity="error",
                    message="`[tool.hf-jobs].timeout` must be a duration string (e.g. '30m') or integer seconds",
                )
        for k in sorted(HF_JOBS_STR_LIST_KEYS):
            if k in hf_jobs:
                lval = hf_jobs[k]
                if k == "secrets" and isinstance(lval, dict):
                    _emit(
                        diags,
                        parsed,
                        line=hline,
                        code="UVJ001",
                        severity="error",
                        message="`[tool.hf-jobs].secrets` must be a list of secret names (e.g. `[\"HF_TOKEN\"]`), never a table of values",
                    )
                elif not isinstance(lval, list) or not all(isinstance(item, str) for item in lval):
                    _emit(diags, parsed, line=hline, code="UVJ001", severity="error", message=f"`[tool.hf-jobs].{k}` must be a list of strings")
        for k in sorted(HF_JOBS_STR_TABLE_KEYS):
            if k in hf_jobs:
                dval = hf_jobs[k]
                if not isinstance(dval, dict) or not all(isinstance(v, str) for v in dval.values()):
                    _emit(diags, parsed, line=hline, code="UVJ001", severity="error", message=f"`[tool.hf-jobs].{k}` must be a table of strings")
        flavor = hf_jobs.get("flavor")
        if flavor is not None:
            if not isinstance(flavor, str) or flavor not in VALID_FLAVORS:
                _emit(diags, parsed, line=hline, code="UVJ001", severity="error", message=f"invalid `[tool.hf-jobs].flavor` = {flavor!r}")

    # UVJ002: nonempty string `image` + prefer `cr.hf.co/vllm/vllm` mirror over Docker Hub
    has_valid_image = False
    if "image" in hf_jobs:
        image = hf_jobs["image"]
        if not isinstance(image, str) or not image.strip():
            _emit(diags, parsed, line=hline, code="UVJ002", severity="error", message="`[tool.hf-jobs].image` must be a nonempty string")
        else:
            has_valid_image = True
            if re.match(r"^(?:docker\.io/)?vllm/vllm-openai(?::|$)", image.strip()):
                _emit(
                    diags,
                    parsed,
                    line=hline,
                    code="UVJ002",
                    severity="warn",
                    message=f"`image = {image!r}` uses Docker Hub; prefer `cr.hf.co/vllm/vllm:<tag>` mirror for faster cold pulls",
                )

    # UVJ003: CLI flag collisions with `hf jobs uv run` (`hf` v2.7.0)
    if not parsed.is_local_launcher:
        for lineno, flag in parsed.cli_flags:
            if flag in HF_UV_RESERVED_FLAGS:
                _emit(
                    diags,
                    parsed,
                    line=lineno,
                    code="UVJ003",
                    severity="error",
                    message=f"CLI flag `{flag}` collides with `hf jobs uv run`; rename it or require `--` in docs (or suppress with `# uvj: ignore=UVJ003`)",
                )

    # UVJ005: bounded smoke-run flag
    declared_flags = {flag for _, flag in parsed.cli_flags}
    if not parsed.is_local_launcher and not (declared_flags & SMOKE_FLAGS):
        _emit(
            diags,
            parsed,
            line=1,
            code="UVJ005",
            severity="warn",
            message="no bounded smoke flag found (--max-samples / --limit / --max-files / --max-minutes / --sample / --max-videos)",
        )

    # UVJ007: `vllm`/`sglang` without a prebuilt `[tool.hf-jobs].image`
    uses_engine = bool((hdr.dep_base_names & ENGINE_PKG_NAMES) or parsed.engine_refs)
    if uses_engine and not has_valid_image and not parsed.is_local_launcher:
        _emit(
            diags,
            parsed,
            line=hline,
            code="UVJ007",
            severity="error",
            message="recipe uses vLLM/SGLang without `[tool.hf-jobs].image`; specify a prebuilt GPU image (e.g. `cr.hf.co/vllm/vllm:<tag>`)",
        )

    # UVJ010: optional offline `hf jobs uv run --dry-run`
    if dry_run and not parsed.is_local_launcher:
        try:
            proc = subprocess.run(
                ["hf", "jobs", "uv", "run", "--dry-run", str(parsed.path), "--", "--help"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode != 0:
                err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:]
                _emit(
                    diags,
                    parsed,
                    line=1,
                    code="UVJ010",
                    severity="error",
                    message=f"`hf jobs uv run --dry-run` failed: {' '.join(err_tail)}",
                )
        except FileNotFoundError:
            _emit(diags, parsed, line=1, code="UVJ010", severity="error", message="`hf` CLI not found on PATH; cannot run `--dry-run`")
        except subprocess.TimeoutExpired:
            _emit(diags, parsed, line=1, code="UVJ010", severity="error", message="`hf jobs uv run --dry-run` timed out after 30s")

    return diags, False


def lint_script(
    path: Path,
    *,
    root: Path = ROOT,
    dry_run: bool = False,
    include_frozen: bool = False,
) -> tuple[list[Diagnostic], bool]:
    parsed = parse_recipe(path, root=root)
    return lint_parsed(parsed, dry_run=dry_run, include_frozen=include_frozen)


def run_typecheck(parsed: ParsedRecipe) -> tuple[list[Diagnostic], dict[str, object]]:
    """Run `ty` on a PEP 723 script via `uv sync --script` + `uv python find --script`."""
    rel = parsed.rel_path
    diags: list[Diagnostic] = []
    if parsed.syntax_error is not None:
        return diags, {"path": rel, "mode": "skipped-syntax-error", "status": "skipped"}

    image = parsed.header.hf_jobs.get("image")
    has_image = isinstance(image, str) and bool(image.strip())
    has_heavy_gpu = has_image or bool(parsed.header.dep_base_names & HEAVY_GPU_PACKAGES)
    env = os.environ.copy()
    env.setdefault("UV_CACHE_DIR", "/tmp/uv-cache")

    if has_heavy_gpu:
        cmd = ["uvx", TY_SPEC, "check", "--ignore", "import-not-found", str(parsed.path)]
        meta: dict[str, object] = {
            "path": rel,
            "mode": "local-partial-gpu-image",
            "note": (
                f"Uses container image {image!r} or heavy GPU deps; local `ty` ignores unresolved container imports. "
                "For full in-image typechecking, copy only this script into an empty temp dir before mounting it into an HF Job."
            ),
        }
    else:
        try:
            sync = subprocess.run(["uv", "sync", "--script", str(parsed.path)], capture_output=True, text=True, timeout=180, env=env)
            if sync.returncode != 0:
                tail = (sync.stderr or sync.stdout).strip().splitlines()[-1:]
                _emit(diags, parsed, line=1, code="UVJ009", severity="error", message=f"`uv sync --script` failed: {' '.join(tail)}")
                return diags, {"path": rel, "mode": "pep723-uv-sync", "status": "sync-failed"}
            py_find = subprocess.run(["uv", "python", "find", "--script", str(parsed.path)], capture_output=True, text=True, timeout=30, env=env)
            py_exe = py_find.stdout.strip()
            if py_find.returncode != 0 or not py_exe:
                tail = (py_find.stderr or py_find.stdout).strip().splitlines()[-1:]
                _emit(diags, parsed, line=1, code="UVJ009", severity="error", message=f"`uv python find --script` failed: {' '.join(tail)}")
                return diags, {"path": rel, "mode": "pep723-uv-sync", "status": "python-find-failed"}
            cmd = ["uvx", TY_SPEC, "check", "--python", py_exe, str(parsed.path)]
            meta = {"path": rel, "mode": "pep723-uv-sync", "python": py_exe}
        except FileNotFoundError:
            _emit(diags, parsed, line=1, code="UVJ009", severity="error", message="`uv` not found on PATH; cannot run `--typecheck`")
            return diags, {"path": rel, "mode": "pep723-uv-sync", "status": "uv-missing"}
        except subprocess.TimeoutExpired as exc:
            cmd_label = " ".join(str(x) for x in exc.cmd[:3]) if isinstance(exc.cmd, (list, tuple)) else str(exc.cmd)
            _emit(diags, parsed, line=1, code="UVJ009", severity="error", message=f"`{cmd_label}` timed out after {int(exc.timeout)}s")
            return diags, {"path": rel, "mode": "pep723-uv-sync", "status": "timeout"}

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
    except FileNotFoundError:
        _emit(diags, parsed, line=1, code="UVJ009", severity="error", message="`uvx` not found on PATH; cannot run `ty`")
        meta["status"] = "uvx-missing"
        return diags, meta
    except subprocess.TimeoutExpired:
        _emit(diags, parsed, line=1, code="UVJ009", severity="error", message="`ty check` timed out after 120s")
        meta["status"] = "timeout"
        return diags, meta

    meta["returncode"] = proc.returncode
    if proc.returncode != 0:
        lines = [line for line in (proc.stdout + "\n" + proc.stderr).splitlines() if line.strip()]
        summary = " | ".join(lines[:4])
        _emit(diags, parsed, line=1, code="UVJ009", severity="error", message=f"`ty check` reported issues: {summary}")
    return diags, meta


def _parse_git_name_status_z(raw: bytes) -> list[str]:
    """Parse `git diff --name-status -z --diff-filter=AMR` output, keeping rename destinations."""
    tokens = [t.decode("utf-8", errors="surrogateescape") for t in raw.split(b"\x00") if t]
    paths: list[str] = []
    i = 0
    while i < len(tokens):
        status = tokens[i]
        if status.startswith(("R", "C")):
            if i + 2 < len(tokens):
                paths.append(tokens[i + 2])
            i += 3
        else:
            if i + 1 < len(tokens):
                paths.append(tokens[i + 1])
            i += 2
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
            if not p.exists():
                raise ValueError(f"path not found: {t}")
            if p.is_dir():
                out_paths.extend(sorted(p.rglob("*.py")))
            elif p.is_file():
                out_paths.append(p)
        return sorted(set(out_paths))
    return list_all_recipe_paths(root)


def main(argv: list[str] | None = None, *, root: Path = ROOT) -> int:
    ap = argparse.ArgumentParser(description="Deterministic validator for uv-scripts HF Jobs recipes.")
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
    tc_meta: list[dict[str, object]] = []
    skipped_frozen = 0

    for script in scripts:
        parsed = parse_recipe(script, root=root)
        diags, was_frozen = lint_parsed(parsed, dry_run=args.dry_run, include_frozen=args.include_frozen)
        if was_frozen:
            skipped_frozen += 1
            continue
        all_diags.extend(diags)
        if args.typecheck:
            tc_diags, meta = run_typecheck(parsed)
            all_diags.extend(tc_diags)
            tc_meta.append(meta)

    errors = [d for d in all_diags if d.severity == "error"]
    warns = [d for d in all_diags if d.severity == "warn"]

    if args.json:
        payload = {
            "checked": len(scripts) - skipped_frozen,
            "skipped_frozen": skipped_frozen,
            "errors": len(errors),
            "warnings": len(warns),
            "diagnostics": [asdict(d) for d in all_diags],
            "typecheck": tc_meta,
        }
        print(json.dumps(payload, indent=2))
    elif args.summary:
        counts = Counter((d.code, d.severity) for d in all_diags)
        print(f"Checked {len(scripts) - skipped_frozen} scripts ({skipped_frozen} frozen skipped): {len(errors)} errors, {len(warns)} warnings")
        for (code, sev), cnt in sorted(counts.items()):
            print(f"  {code} [{sev:5s}]: {cnt:3d}")
    else:
        for d in all_diags:
            print(f"{d.path}:{d.line}: {d.code} [{d.severity}] {d.message}")
        print(
            f"\nChecked {len(scripts) - skipped_frozen} scripts ({skipped_frozen} frozen skipped): "
            f"{len(errors)} errors, {len(warns)} warnings",
            file=sys.stderr,
        )

    if errors or (args.strict and warns):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
