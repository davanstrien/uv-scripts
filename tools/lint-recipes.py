#!/usr/bin/env python3
"""Ruff-style static & optional type/dry-run validator for uv-scripts HF Jobs recipes.

Zero third-party dependencies (Python 3.11+ stdlib). Runs in <1s locally or in CI
(`.github/workflows/check-run-on-jobs.yml`) and doubles as a machine-readable contract
check for coding agents authoring or updating recipes.

Rules:
  UVJ001 [error] Missing/invalid PEP 723 `# /// script` header; [warn] missing `[tool.hf-jobs]`
  UVJ002 [error] Unknown `[tool.hf-jobs]` key or invalid flavor; [warn] missing `timeout` or low-availability flavor without `scheduling_timeout`
  UVJ003 [error] Script CLI flag collides with `hf jobs uv run` options (e.g. --timeout, --dry-run, --json, --flavor)
  UVJ004 [error] Hub-writing script missing `--private`; [warn] missing fail-closed `.private is True` check
  UVJ005 [warn]  Missing bounded smoke-test flag (--max-samples / --limit / --max-files / --max-minutes)
  UVJ006 [warn]  `saturate` script behind 0.3.7, missing `--retry-errors`, or missing `read_output()`
  UVJ007 [error] Script imports/depends on `vllm`/`sglang` without `[tool.hf-jobs].image`
  UVJ008 [warn]  `--enforce-eager` on OCR or <2B scripts (measured 3.4x decode slowdown)
  UVJ010 [error] Offline `hf jobs uv run --dry-run` failure (--dry-run)
  UVJ011 [warn]  Provenance stamp uses raw `ACCELERATOR` as `--flavor` or omits `HF_JOB_ID` gate

By default, recipes marked `[tool.uv-scripts] maintenance = "frozen"` are skipped
(pass `--include-frozen` to lint them too). Local launcher scripts that spawn Jobs
via `run_uv_job`/`run_job`/`hf jobs` are skipped for in-Job flag-collision checks.

Per-file suppression comment: `# uvj: ignore=UVJ004,UVJ005`
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tomllib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RECIPE_DIRS = (
    "build-atlas",
    "classification",
    "data-processing",
    "deduplication",
    "embeddings",
    "gliner",
    "iiif-tiles",
    "object-detection",
    "ocr",
    "sam3",
    "transcription",
    "video",
    "vllm",
    "vlm-object-detection",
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
        "--format",
        "--json",
        "--quiet",
        "-q",
        "--token",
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


def parse_pep723(text: str) -> tuple[dict | None, str | None]:
    m = re.search(r"(?m)^# /// script\s*\n((?:#(?: .*)?\n)+?)# ///\s*$", text)
    if not m:
        return None, "missing `# /// script` PEP 723 header"
    raw = "\n".join(
        line[2:] if line.startswith("# ") else (line[1:] if line.startswith("#") else line)
        for line in m.group(1).splitlines()
    )
    try:
        return tomllib.loads(raw), None
    except tomllib.TOMLDecodeError as exc:
        return None, f"invalid PEP 723 TOML: {exc}"


def parse_ignores(text: str) -> set[str]:
    ignored: set[str] = set()
    for m in re.finditer(r"#\s*uvj:\s*ignore\s*=\s*([A-Z0-9,\s]+)", text):
        for code in m.group(1).split(","):
            code = code.strip()
            if code:
                ignored.add(code)
    return ignored


def extract_cli_flags(tree: ast.AST, text: str) -> list[tuple[str, int]]:
    flags: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("add_argument", "option"):
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-"):
                        flags.setdefault(arg.value, getattr(arg, "lineno", 1))
    for m in re.finditer(r"""add_argument\(\s*['"](-[^'"]+)['"]""", text):
        flags.setdefault(m.group(1), text[: m.start()].count("\n") + 1)
    return sorted(flags.items())


def extract_imported_roots(tree: ast.AST) -> set[str]:
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return mods


def parse_semver(spec: str) -> tuple[int, ...] | None:
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", spec)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def dep_base_names(deps: list[str]) -> set[str]:
    return {re.split(r"[<>=!~;\[\s@]", d)[0].strip().lower() for d in deps if d.strip()}


def is_local_job_launcher(text: str, hf_jobs: dict) -> bool:
    """True when a script runs locally to launch/orchestrate remote HF Jobs itself."""
    if hf_jobs:
        return False
    return bool(re.search(r"\b(run_uv_job|run_job|create_scheduled_uv_job)\s*\(|\[\"hf\",\s*\"jobs\"", text))


def lint_script(
    path: Path,
    *,
    root: Path,
    dry_run: bool = False,
    include_frozen: bool = False,
) -> tuple[list[Diagnostic], bool]:
    """Return `(diagnostics, skipped_frozen)` for one script."""
    rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    ignores = parse_ignores(text)
    diags: list[Diagnostic] = []

    def add(code: str, severity: str, message: str, line: int = 1) -> None:
        if code not in ignores:
            diags.append(Diagnostic(path=rel, code=code, severity=severity, message=message, line=line))

    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError as exc:
        add("UVJ001", "error", f"syntax error: {exc.msg}", exc.lineno or 1)
        return diags, False

    meta, err = parse_pep723(text)
    deps: list[str] = []
    hf_jobs: dict = {}
    uv_scripts_meta: dict = {}
    if err or meta is None:
        add("UVJ001", "error", err or "missing PEP 723 header")
    else:
        deps = list(meta.get("dependencies") or [])
        tool = meta.get("tool") or {}
        hf_jobs = tool.get("hf-jobs") or {}
        uv_scripts_meta = tool.get("uv-scripts") or {}

        if not include_frozen and uv_scripts_meta.get("maintenance") == "frozen":
            return [], True

        if not hf_jobs and not is_local_job_launcher(text, hf_jobs):
            add("UVJ001", "warn", "missing `[tool.hf-jobs]` launch defaults table")
        elif hf_jobs:
            unknown = sorted(set(hf_jobs) - VALID_HF_JOBS_KEYS)
            if unknown:
                add("UVJ002", "error", f"unknown `[tool.hf-jobs]` key(s): {', '.join(unknown)}")
            flavor = hf_jobs.get("flavor")
            if flavor and flavor not in VALID_FLAVORS:
                add("UVJ002", "error", f"invalid `[tool.hf-jobs].flavor`: {flavor!r}")
            elif flavor in FREQUENTLY_LOW_FLAVORS and "scheduling_timeout" not in hf_jobs:
                add(
                    "UVJ002",
                    "warn",
                    f"flavor `{flavor}` is frequently low-availability; prefer `a10g-small`/`a100-large`/`h200` or set `scheduling_timeout`",
                )
            if "timeout" not in hf_jobs:
                add("UVJ002", "warn", "`[tool.hf-jobs]` omits explicit `timeout` (defaults to 30m)")

    launcher = is_local_job_launcher(text, hf_jobs)

    # UVJ003: CLI flag collisions with `hf jobs uv run` (skip for local job-launcher scripts)
    cli_flags = extract_cli_flags(tree, text)
    flag_names = {f for f, _ in cli_flags}
    if not launcher:
        for fl, lineno in cli_flags:
            if fl in HF_UV_RESERVED_FLAGS:
                add(
                    "UVJ003",
                    "error",
                    f"script flag `{fl}` collides with `hf jobs uv run` (CLI steals it unless callers pass `--`)",
                    lineno,
                )

    # UVJ004: Privacy contract for Hub-writing scripts
    writes_hub = bool(re.search(r"\b(create_repo|push_to_hub)\s*\(", text))
    if writes_hub and not launcher:
        if "--private" not in flag_names and "--private" not in text:
            add("UVJ004", "error", "Hub-writing script does not expose `--private`")
        elif not re.search(r"\.private\s+(?:is\s+(?:not\s+)?True|[=!]=\s*True)", text):
            add(
                "UVJ004",
                "warn",
                "exposes `--private` without fail-closed `.private is True` verification after `create_repo(..., exist_ok=True)`",
            )

    # UVJ005: Bounded smoke-test flag
    smoke_flags = {"--max-samples", "--limit", "--max-files", "--max-minutes", "--num-samples", "--max-clips"}
    if not launcher and not (flag_names & smoke_flags) and not any(sf in text for sf in smoke_flags):
        add("UVJ005", "warn", "no bounded smoke flag found (--max-samples / --limit / --max-files / --max-minutes)")

    # UVJ006: saturate contract
    imports = extract_imported_roots(tree)
    sat_deps = [d for d in deps if re.split(r"[<>=!~;\[\s@]", d)[0].strip().lower() == "saturate"]
    if "saturate" in imports or sat_deps:
        if sat_deps:
            ver = parse_semver(sat_deps[0])
            if ver and ver < MIN_SATURATE_VERSION:
                add(
                    "UVJ006",
                    "warn",
                    f"`{sat_deps[0]}` predates `0.3.7` (misses PyArrow exit-hang fix #50482 and agent diagnostics)",
                )
        if "--retry-errors" not in flag_names and "retry_errors" not in text:
            add("UVJ006", "warn", "`saturate` script does not expose `--retry-errors`")
        if "read_output" not in text:
            add("UVJ006", "warn", "`saturate` script does not use `read_output()` healing reader")

    # UVJ007: vLLM/SGLang scripts must declare [tool.hf-jobs].image
    dep_names = dep_base_names(deps)
    uses_engine_pkg = bool({"vllm", "sglang"} & (imports | dep_names))
    if uses_engine_pkg and not hf_jobs.get("image"):
        add(
            "UVJ007",
            "error",
            "script depends on `vllm`/`sglang` without `[tool.hf-jobs].image` (forces slow pip build on stock uv image)",
        )

    # UVJ008: --enforce-eager warning on OCR / tiny models
    if "--enforce-eager" in text and (rel.startswith("ocr/") or re.search(r"0\.[5689]B|1B", text)):
        add(
            "UVJ008",
            "warn",
            "`--enforce-eager` on OCR/<2B models slowed LightOnOCR-3-0.8B 3.4x even on 7-page smokes",
        )

    # UVJ011: AGENTS.md provenance stamp guard (never pass raw ACCELERATOR to --flavor)
    if re.search(r"--flavor\s+\{[^}]*ACCELERATOR", text) or (
        "ACCELERATOR" in text and "HF_JOB_FLAVOR" not in text and "## Reproduction" in text
    ):
        add(
            "UVJ011",
            "warn",
            "provenance stamp appears to use raw `ACCELERATOR` instead of `HF_JOB_FLAVOR` (see AGENTS.md)",
        )

    # UVJ010: optional offline `hf jobs uv run --dry-run`
    if dry_run and not launcher:
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            HF_TOKEN="offline-placeholder",
            NO_COLOR="1",
            HF_HUB_DISABLE_TELEMETRY="1",
        )
        res = subprocess.run(
            ["hf", "jobs", "uv", "run", "--dry-run", str(path)],
            env=env,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            lines = (res.stderr or res.stdout).strip().splitlines()
            err_msg = lines[-1] if lines else "dry-run failed"
            add("UVJ010", "error", f"`hf jobs uv run --dry-run` failed: {err_msg}")

    return diags, False


def run_typecheck(path: Path, *, root: Path, exclude_newer: str | None = None) -> tuple[int, str]:
    """Run `ty` on a PEP 723 script.

    - Pure-Python / `saturate` scripts (no heavy CUDA/image-provided imports): `uv sync --script`
      + `uvx ty check --python $(uv python find --script ...)`.
    - Container-image / CUDA scripts: runs local `ty check --ignore import-not-found` and prints a
      copy-paste `cpu-basic` HF Job command (~$0.0001) to run full in-image type checking.
    """
    rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    meta, _ = parse_pep723(text)
    deps = list((meta or {}).get("dependencies") or [])
    hf_jobs = ((meta or {}).get("tool") or {}).get("hf-jobs") or {}
    dep_names = dep_base_names(deps)
    tree = ast.parse(text, filename=rel)
    imports = extract_imported_roots(tree)

    needs_container_env = bool(
        (HEAVY_NATIVE_DEPS & (dep_names | imports))
        or (hf_jobs.get("image") and ({"vllm", "sglang", "torch", "transformers"} & imports) - dep_names)
    )

    uv_env = dict(os.environ, UV_CACHE_DIR=os.environ.get("UV_CACHE_DIR", "/tmp/uv-cache"))
    if needs_container_env:
        img = hf_jobs.get("image") or "<prebuilt-cuda-image>"
        res = subprocess.run(
            ["uvx", "ty", "check", "--ignore", "import-not-found", str(path)],
            env=uv_env,
            capture_output=True,
            text=True,
        )
        job_cmd = (
            f"hf jobs run --flavor cpu-basic --timeout 5m -v ./:/repo:ro {img} "
            f"sh -c 'uvx ty check --python /usr/bin/python3 /repo/{rel}'"
        )
        out = (
            f"[container/CUDA deps detected for {rel}]\n"
            f"  Local syntax/type check (--ignore import-not-found): rc={res.returncode}\n"
            f"{res.stdout}{res.stderr}".rstrip()
            + f"\n  Full in-image typecheck on Jobs (~$0.0001 cpu-basic):\n    {job_cmd}"
        )
        return res.returncode, out

    sync_cmd = ["uv", "sync", "--script", str(path)]
    if exclude_newer:
        sync_cmd.extend(["--exclude-newer", exclude_newer])
    sres = subprocess.run(sync_cmd, env=uv_env, capture_output=True, text=True)
    if sres.returncode != 0:
        return sres.returncode, f"[uv sync --script failed for {rel}]\n{sres.stderr or sres.stdout}"

    py_path = subprocess.check_output(
        ["uv", "python", "find", "--script", str(path)],
        env=uv_env,
        text=True,
    ).strip()
    tres = subprocess.run(
        ["uvx", "ty", "check", "--python", py_path, str(path)],
        env=uv_env,
        capture_output=True,
        text=True,
    )
    return tres.returncode, f"[pure-Python PEP 723 ty check: {rel} via {py_path}]\n{tres.stdout}{tres.stderr}".rstrip()


def _is_recipe_path(path: Path, root: Path) -> bool:
    if not path.is_file() or path.suffix != ".py" or not path.is_relative_to(root):
        return False
    rel = str(path.relative_to(root))
    return any(rel.startswith(d + "/") for d in RECIPE_DIRS)


def discover_scripts(targets: list[str], *, root: Path, base: str | None) -> list[Path]:
    if base:
        diff_range = f"{base}...HEAD" if base != "WORKTREE" else "HEAD"
        out = subprocess.check_output(
            ["git", "-C", str(root), "diff", "--name-only", "--diff-filter=AM", diff_range],
            text=True,
        )
        files = [root / line.strip() for line in out.splitlines() if line.strip()]
        return sorted(p for p in files if _is_recipe_path(p, root))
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
    found: list[Path] = []
    for d in RECIPE_DIRS:
        sub = root / d
        if sub.is_dir():
            found.extend(sorted(sub.rglob("*.py")))
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ruff-style validator for uv-scripts HF Jobs recipes.")
    ap.add_argument("paths", nargs="*", help="Files or directories to check (default: all recipe folders)")
    ap.add_argument("--changed", action="store_true", help="Check only uncommitted git-modified/added recipe scripts")
    ap.add_argument("--base", help="Check only recipe scripts added/modified relative to <git-ref>...HEAD (for PR CI)")
    ap.add_argument("--include-frozen", action="store_true", help="Also lint recipes marked maintenance='frozen'")
    ap.add_argument("--dry-run", action="store_true", help="Also run offline `hf jobs uv run --dry-run` on each script")
    ap.add_argument("--typecheck", action="store_true", help="Also run `ty` via `uv sync --script` (or print cpu-basic Jobs command)")
    ap.add_argument("--json", action="store_true", help="Emit JSON diagnostics")
    ap.add_argument("--summary", action="store_true", help="Print compact rule-count summary instead of every line")
    ap.add_argument("--strict", action="store_true", help="Fail on warnings as well as errors")
    args = ap.parse_args(argv)

    base = "WORKTREE" if args.changed else args.base
    scripts = discover_scripts(args.paths, root=ROOT, base=base)
    all_diags: list[Diagnostic] = []
    skipped_frozen = 0
    for sc in scripts:
        diags, was_frozen = lint_script(
            sc,
            root=ROOT,
            dry_run=args.dry_run,
            include_frozen=args.include_frozen,
        )
        if was_frozen:
            skipped_frozen += 1
        all_diags.extend(diags)

    errors = [d for d in all_diags if d.severity == "error"]
    warns = [d for d in all_diags if d.severity == "warn"]
    checked = len(scripts) - skipped_frozen

    if args.json:
        print(
            json.dumps(
                {
                    "scripts_checked": checked,
                    "skipped_frozen": skipped_frozen,
                    "errors": len(errors),
                    "warnings": len(warns),
                    "by_code": dict(Counter(d.code for d in all_diags)),
                    "diagnostics": [asdict(d) for d in all_diags],
                },
                indent=2,
            )
        )
    elif args.summary:
        by_code = Counter((d.code, d.severity) for d in all_diags)
        print(f"Checked {checked} scripts ({skipped_frozen} frozen skipped): {len(errors)} errors, {len(warns)} warnings")
        for (code, sev), cnt in sorted(by_code.items()):
            print(f"  {code} [{sev:5s}]: {cnt:3d}")
    else:
        for d in all_diags:
            print(f"{d.path}:{d.line}: {d.code} [{d.severity}] {d.message}")
        print(
            f"\nChecked {checked} scripts ({skipped_frozen} frozen skipped): {len(errors)} errors, {len(warns)} warnings",
            file=sys.stderr,
        )

    tc_fail = 0
    if args.typecheck:
        for sc in scripts:
            _, was_frozen = lint_script(sc, root=ROOT, include_frozen=args.include_frozen)
            if was_frozen:
                continue
            rc, msg = run_typecheck(sc, root=ROOT)
            print("\n" + msg)
            if rc != 0:
                tc_fail += 1

    if errors or tc_fail or (args.strict and warns):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
