#!/usr/bin/env python3
"""Shared PEP 723 + AST parser for uv-scripts recipes (Python 3.11+ stdlib only).

Parses a recipe script once using `ast`, `tokenize`, and strict PEP 723 TOML so
validators and catalog tools inspect executable code and validated header fields
instead of fragile raw-text regexes.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

# Non-recipe top-level folders (matches tools/recipe-status.py + org-card Space + local-only agent-traces).
NOT_RECIPE_FOLDERS = frozenset(
    {
        "tools",
        "tests",
        "skills",
        "maintenance",
        "run-on-jobs",
        "org-card",
        "agent-traces",  # local-introspection scripts run with plain `uv run`, not HF Jobs
    }
)

PEP723_BLOCK = re.compile(
    r"(?m)^# /// (?P<type>[a-zA-Z0-9-]+)$\s(?P<content>(^#(| .*)$\s)+)^# ///$"
)

_IGNORE_RE = re.compile(r"#\s*uvj:\s*ignore\s*=\s*([A-Z0-9,\s]+)")
_SMALL_MODEL_RE = re.compile(r"(?<![0-9.])(?:0\.[0-9]+|1(?:\.[0-9]+)?)B(?![0-9A-Za-z])")

HUB_REPO_WRITE_FUNCS = frozenset({"create_repo", "push_to_hub", "upload_folder", "upload_file"})
HUB_BUCKET_WRITE_FUNCS = frozenset({"create_bucket", "sync_bucket", "batch_bucket_files"})
HUB_INFO_FUNCS = frozenset({"dataset_info", "model_info", "repo_info", "space_info", "bucket_info"})
DATASET_OUTPUT_SINKS = frozenset({"pump", "ParquetSink", "FileSink", "drain"})
LOCAL_LAUNCHER_FUNCS = frozenset({"run_uv_job", "run_job", "create_scheduled_uv_job"})
HF_JOBS_SUBMIT_SUBCOMMANDS = frozenset({"run", "uv", "scheduled", "rerun"})
CLI_NS_NAMES = frozenset({"args", "opts", "options", "cfg", "config", "params", "namespace"})


@dataclass
class HeaderResult:
    present: bool = False
    raw: dict | None = None
    dependencies: list[str] = field(default_factory=list)
    hf_jobs: dict = field(default_factory=dict)
    uv_scripts: dict = field(default_factory=dict)
    uv_config: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


@dataclass
class ParsedRecipe:
    path: Path
    rel_path: str
    syntax_error: tuple[int, str] | None = None
    header: HeaderResult = field(default_factory=HeaderResult)
    ignores: set[str] = field(default_factory=set)
    imports: set[str] = field(default_factory=set)
    cli_flags: dict[str, int] = field(default_factory=dict)
    repo_writes: set[str] = field(default_factory=set)
    bucket_writes: set[str] = field(default_factory=set)
    private_verified: bool = False
    engine_backends: set[str] = field(default_factory=set)
    is_local_launcher: bool = False
    read_output_called: bool = False
    retry_errors_kwarg: bool = False
    enforce_eager_used: bool = False
    small_model_detected: bool = False
    stamp_uses_raw_accelerator: bool = False
    stamp_unconditional_jobs_claim: bool = False


def is_recipe_path(path: Path, root: Path) -> bool:
    """True for `<recipe-folder>/**/*.py` outside tooling/hidden folders."""
    if not path.is_file() or path.suffix != ".py":
        return False
    try:
        rel = path.relative_to(root)
    except ValueError:
        return False
    if len(rel.parts) < 2:
        return False
    top = rel.parts[0]
    if top.startswith(".") or top in NOT_RECIPE_FOLDERS:
        return False
    return True


def list_all_recipe_paths(root: Path) -> list[Path]:
    found: list[Path] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith(".") or entry.name in NOT_RECIPE_FOLDERS:
            continue
        found.extend(sorted(entry.rglob("*.py")))
    return found


def parse_pep723_header(text: str) -> HeaderResult:
    """Strictly parse and type-check PEP 723 `# /// script` metadata."""
    res = HeaderResult()
    blocks = [m for m in PEP723_BLOCK.finditer(text) if m.group("type") == "script"]
    if len(blocks) > 1:
        res.present = True
        res.errors.append("more than one `# /// script` block")
        return res
    if not blocks:
        if re.search(r"(?m)^# /// script\b", text):
            res.present = True
            res.errors.append("`# /// script` block is not closed by `# ///`, or has a line without `#`")
        else:
            res.errors.append("missing `# /// script` PEP 723 header")
        return res

    res.present = True
    lines = [
        line[2:] if line.startswith("# ") else line[1:]
        for line in blocks[0].group("content").splitlines(keepends=True)
    ]
    try:
        parsed = tomllib.loads("".join(lines))
    except tomllib.TOMLDecodeError as exc:
        res.errors.append(f"invalid PEP 723 TOML: {exc}")
        return res

    res.raw = parsed

    req_py = parsed.get("requires-python")
    if req_py is not None and (not isinstance(req_py, str) or not req_py.strip()):
        res.errors.append("`requires-python` in PEP 723 header must be a nonempty string")

    deps = parsed.get("dependencies")
    if deps is not None:
        if not isinstance(deps, list) or not all(isinstance(d, str) for d in deps):
            res.errors.append("`dependencies` in PEP 723 header must be a list of strings")
        else:
            res.dependencies = list(deps)

    tool = parsed.get("tool")
    if tool is not None:
        if not isinstance(tool, dict):
            res.errors.append("`[tool]` in PEP 723 header must be a table")
            return res
        hf_jobs = tool.get("hf-jobs")
        if hf_jobs is not None:
            if not isinstance(hf_jobs, dict):
                res.errors.append("`[tool.hf-jobs]` must be a table")
            else:
                res.hf_jobs = hf_jobs
        uv_scripts = tool.get("uv-scripts")
        if uv_scripts is not None:
            if not isinstance(uv_scripts, dict):
                res.errors.append("`[tool.uv-scripts]` must be a table")
            else:
                res.uv_scripts = uv_scripts
        uv_cfg = tool.get("uv")
        if uv_cfg is not None:
            if not isinstance(uv_cfg, dict):
                res.errors.append("`[tool.uv]` must be a table")
            else:
                res.uv_config = uv_cfg

    return res


def parse_comment_ignores(text: str) -> set[str]:
    """Extract `# uvj: ignore=...` codes strictly from real Python comment tokens."""
    ignored: set[str] = set()
    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        for tok in tokens:
            if tok.type != tokenize.COMMENT:
                continue
            for m in _IGNORE_RE.finditer(tok.string):
                for raw_code in m.group(1).split(","):
                    code = raw_code.strip()
                    if re.fullmatch(r"UVJ\d{3}", code):
                        ignored.add(code)
    except (tokenize.TokenError, IndentationError):
        pass
    return ignored


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _is_docstring_expr(parent: ast.AST, node: ast.AST) -> bool:
    if not isinstance(node, ast.Expr):
        return False
    if not (isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
        return False
    if isinstance(parent, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return bool(parent.body) and parent.body[0] is node
    return False


def _render_stringish(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
            elif isinstance(v, ast.FormattedValue):
                parts.append("{" + ast.unparse(v.value) + "}")
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _render_stringish(node.left)
        right = _render_stringish(node.right)
        if left is not None or right is not None:
            return (left or "") + (right or "")
    return None


def _is_strictly_bucket_target(node: ast.AST) -> bool:
    """True only when every branch of `node` is demonstrably a `buckets/` or `hf://buckets/` target."""
    if isinstance(node, ast.IfExp):
        return _is_strictly_bucket_target(node.body) and _is_strictly_bucket_target(node.orelse)
    rendered = _render_stringish(node)
    return rendered is not None and (rendered.startswith("buckets/") or rendered.startswith("hf://buckets/"))


def _expr_mentions_any_name(node: ast.AST, names: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and "HF_JOB_ID" in sub.value:
            return True
        if isinstance(sub, ast.Name) and sub.id in names:
            return True
    return False


def _is_fail_closed_branch(stmts: list[ast.stmt]) -> bool:
    for st in stmts:
        for sub in ast.walk(st):
            if isinstance(sub, ast.Raise):
                return True
            if isinstance(sub, ast.Call) and _call_name(sub) in ("exit", "abort"):
                return True
    return False


def _is_repo_info_private_attr(node: ast.AST, info_vars: set[str]) -> bool:
    """True for `<repo_info_call>.private` or `<info_var>.private`, excluding `args.private`."""
    if not (isinstance(node, ast.Attribute) and node.attr == "private"):
        return False
    base = node.value
    if isinstance(base, ast.Call) and _call_name(base) in HUB_INFO_FUNCS:
        return True
    if isinstance(base, ast.Name) and base.id in info_vars and base.id not in CLI_NS_NAMES:
        return True
    return False


def _test_checks_repo_privacy(test: ast.AST, info_vars: set[str]) -> bool:
    for sub in ast.walk(test):
        if isinstance(sub, ast.Compare):
            sides = [sub.left, *sub.comparators]
            if any(_is_repo_info_private_attr(s, info_vars) for s in sides) and any(
                isinstance(s, ast.Constant) and s.value is True for s in sides
            ):
                return True
        elif isinstance(sub, ast.UnaryOp) and isinstance(sub.op, ast.Not):
            if _is_repo_info_private_attr(sub.operand, info_vars):
                return True
    return False


def _is_hf_jobs_submit_list(node: ast.AST) -> bool:
    if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 3:
        first, second, third = node.elts[0], node.elts[1], node.elts[2]
        return (
            isinstance(first, ast.Constant)
            and first.value == "hf"
            and isinstance(second, ast.Constant)
            and second.value == "jobs"
            and isinstance(third, ast.Constant)
            and third.value in HF_JOBS_SUBMIT_SUBCOMMANDS
        )
    return False


def _expr_references_hf_datasets_uri(node: ast.AST, ds_uri_vars: set[str]) -> bool:
    rendered = _render_stringish(node)
    if rendered is not None and "hf://datasets/" in rendered:
        return True
    if isinstance(node, ast.Name) and node.id in ds_uri_vars:
        return True
    for sub in ast.walk(node):
        r = _render_stringish(sub)
        if r is not None and "hf://datasets/" in r:
            return True
        if isinstance(sub, ast.Name) and sub.id in ds_uri_vars:
            return True
    return False


def parse_recipe(path: Path, *, root: Path) -> ParsedRecipe:
    rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    parsed = ParsedRecipe(
        path=path,
        rel_path=rel,
        header=parse_pep723_header(text),
    )

    try:
        tree = ast.parse(text, filename=rel)
    except (SyntaxError, ValueError) as exc:
        lineno = getattr(exc, "lineno", None) or 1
        msg = getattr(exc, "msg", None) or str(exc)
        parsed.syntax_error = (lineno, msg)
        return parsed

    parsed.ignores = parse_comment_ignores(text)

    # First lightweight pass: track variables assigned from repo_info calls, HF_JOB_ID, or `hf://datasets/` URIs.
    info_vars: set[str] = set()
    job_id_vars: set[str] = set()
    ds_uri_vars: set[str] = set()

    def _collect_bindings(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if _is_docstring_expr(node, child):
                continue
            if isinstance(child, (ast.Assign, ast.AnnAssign)):
                val = child.value
                targets = child.targets if isinstance(child, ast.Assign) else [child.target]
                names = [t.id for t in targets if isinstance(t, ast.Name)]
                if val is not None and names:
                    if isinstance(val, ast.Call) and _call_name(val) in HUB_INFO_FUNCS:
                        info_vars.update(names)
                    if _expr_mentions_any_name(val, job_id_vars):
                        job_id_vars.update(names)
                    if _expr_references_hf_datasets_uri(val, ds_uri_vars):
                        ds_uri_vars.update(names)
            _collect_bindings(child)

    _collect_bindings(tree)

    exec_strings: list[str] = []

    def _visit(node: ast.AST, in_job_id_gate: bool) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                parsed.imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            parsed.imports.add(node.module.split(".")[0])
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = node.value
            exec_strings.append(s)
            if s == "--enforce-eager":
                parsed.enforce_eager_used = True
            if _SMALL_MODEL_RE.search(s):
                parsed.small_model_detected = True
            if ("Produced on [Hugging Face Jobs]" in s or "Produced on HF Jobs" in s) and not in_job_id_gate:
                parsed.stamp_unconditional_jobs_claim = True
        elif isinstance(node, ast.JoinedStr):
            rendered = _render_stringish(node) or ""
            exec_strings.append(rendered)
            if _SMALL_MODEL_RE.search(rendered):
                parsed.small_model_detected = True
            if ("Produced on [Hugging Face Jobs]" in rendered or "Produced on HF Jobs" in rendered) and not in_job_id_gate:
                parsed.stamp_unconditional_jobs_claim = True
            if re.search(r"--flavor\s+\{[^}]*ACCELERATOR", rendered):
                parsed.stamp_uses_raw_accelerator = True
        elif isinstance(node, ast.Call):
            cname = _call_name(node)
            if cname in ("add_argument", "option"):
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-"):
                        parsed.cli_flags.setdefault(arg.value, getattr(arg, "lineno", 1))
            if cname in HUB_REPO_WRITE_FUNCS:
                # `dataset.push_to_hub("buckets/...")` writes to an HF Bucket, not a Hub repo.
                target_arg: ast.AST | None = node.args[0] if node.args else None
                if target_arg is None:
                    for kw in node.keywords:
                        if kw.arg == "repo_id":
                            target_arg = kw.value
                            break
                if cname == "push_to_hub" and target_arg is not None and _is_strictly_bucket_target(target_arg):
                    parsed.bucket_writes.add("push_to_hub(buckets/)")
                else:
                    parsed.repo_writes.add(cname)
            if cname in HUB_BUCKET_WRITE_FUNCS:
                parsed.bucket_writes.add(cname)
            if cname in DATASET_OUTPUT_SINKS:
                # Detect `pump(..., output="hf://datasets/...")` or `ParquetSink("hf://datasets/...")`
                out_exprs: list[ast.AST] = []
                for kw in node.keywords:
                    if kw.arg in ("output", "outdir", "path", "sink"):
                        out_exprs.append(kw.value)
                if cname in ("ParquetSink", "FileSink") and node.args:
                    out_exprs.append(node.args[0])
                elif cname == "pump" and len(node.args) >= 5:
                    out_exprs.append(node.args[4])
                if any(_expr_references_hf_datasets_uri(e, ds_uri_vars) for e in out_exprs):
                    parsed.repo_writes.add(f"{cname}(hf://datasets/)")
            if cname in LOCAL_LAUNCHER_FUNCS:
                parsed.is_local_launcher = True
            if cname == "read_output":
                parsed.read_output_called = True
            if cname == "Engine":
                for kw in node.keywords:
                    if kw.arg == "engine" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        parsed.engine_backends.add(kw.value.value.lower())
            if cname in ("pump", "Engine", "LLM"):
                for kw in node.keywords:
                    if kw.arg == "retry_errors":
                        parsed.retry_errors_kwarg = True
                    if kw.arg == "enforce_eager" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        parsed.enforce_eager_used = True
            if cname in ("run", "Popen", "check_output", "check_call"):
                if node.args and _is_hf_jobs_submit_list(node.args[0]):
                    parsed.is_local_launcher = True
                for kw in node.keywords:
                    if kw.arg == "args" and _is_hf_jobs_submit_list(kw.value):
                        parsed.is_local_launcher = True
        elif isinstance(node, ast.If):
            if _test_checks_repo_privacy(node.test, info_vars) and (
                _is_fail_closed_branch(node.body) or _is_fail_closed_branch(node.orelse)
            ):
                parsed.private_verified = True
            branch_gated = in_job_id_gate or _expr_mentions_any_name(node.test, job_id_vars)
            _visit(node.test, in_job_id_gate)
            for st in node.body:
                _visit(st, branch_gated)
            for st in node.orelse:
                _visit(st, in_job_id_gate)
            return
        elif isinstance(node, ast.IfExp):
            body_gated = in_job_id_gate or _expr_mentions_any_name(node.test, job_id_vars)
            _visit(node.test, in_job_id_gate)
            _visit(node.body, body_gated)
            _visit(node.orelse, in_job_id_gate)
            return
        elif isinstance(node, ast.Assert):
            if _test_checks_repo_privacy(node.test, info_vars):
                parsed.private_verified = True

        for child in ast.iter_child_nodes(node):
            if _is_docstring_expr(node, child):
                continue
            _visit(child, in_job_id_gate)

    _visit(tree, False)

    if parsed.header.hf_jobs:
        parsed.is_local_launcher = False

    joined = "\n".join(exec_strings)
    if "## Reproduction" in joined and "ACCELERATOR" in joined and "HF_JOB_FLAVOR" not in joined:
        parsed.stamp_uses_raw_accelerator = True

    return parsed
