"""PEP 723 + AST metadata extractor for uv-scripts recipes.

Provides deterministic, stdlib-only extraction of:
  - PEP 723 `# /// script` headers (`requires-python`, `dependencies`, `[tool.hf-jobs]`, `[tool.uv-scripts]`)
  - Comment-only `# uvj: ignore=...` directives (via `tokenize`, never strings/docstrings)
  - `argparse` CLI flags (`add_argument(...)`), imports, and `saturate` engine names (AST only)
  - Local `hf jobs` submission launcher detection (AST only)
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

# Scripts inside recipe folders that are documented and run locally with plain `uv run` (not `hf jobs uv run`).
LOCAL_ONLY_SCRIPTS = frozenset(
    {
        "build-atlas/atlas-deploy.py",
    }
)

PEP723_START_RE = re.compile(r"(?m)^# /// script\s*$")
PEP723_BLOCK_RE = re.compile(r"(?m)^# /// (?P<type>[a-zA-Z0-9-]+)\s*\n(?P<content>(^#(| .*)$\n)*?)^# ///\s*$")
IGNORE_COMMENT_RE = re.compile(r"uvj:\s*ignore\s*=\s*([A-Za-z0-9_,\s-]+)")

ENGINE_PKG_NAMES = frozenset({"vllm", "sglang"})
HF_JOBS_SUBMIT_SUBCOMMANDS = frozenset({"run", "uv", "scheduled"})


@dataclass
class HeaderResult:
    data: dict[str, object] = field(default_factory=dict)
    hf_jobs: dict[str, object] = field(default_factory=dict)
    uv_scripts: dict[str, object] = field(default_factory=dict)
    dependencies: list[str] = field(default_factory=list)
    dep_base_names: set[str] = field(default_factory=set)
    block_start_line: int = 1
    errors: list[tuple[int, str]] = field(default_factory=list)


@dataclass
class ParsedRecipe:
    path: Path
    rel_path: str
    header: HeaderResult
    syntax_error: tuple[int, str] | None = None
    cli_flags: list[tuple[int, str]] = field(default_factory=list)  # (lineno, "--flag")
    imported_roots: set[str] = field(default_factory=set)
    engine_refs: set[str] = field(default_factory=set)  # {"vllm", "sglang"}
    is_local_launcher: bool = False
    ignored_file_codes: set[str] = field(default_factory=set)
    ignored_line_codes: dict[int, set[str]] = field(default_factory=dict)

    @property
    def maintenance_state(self) -> str:
        val = self.header.uv_scripts.get("maintenance")
        return str(val) if isinstance(val, str) else ""

    @property
    def is_frozen(self) -> bool:
        return self.maintenance_state == "frozen"

    def is_ignored(self, code: str, line: int) -> bool:
        if code in self.ignored_file_codes:
            return True
        return code in self.ignored_line_codes.get(line, set())


def is_recipe_path(path: Path, root: Path) -> bool:
    """Return True if `path` is a `.py` file inside an active recipe folder under `root`."""
    try:
        rel = path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    if path.suffix != ".py" or len(rel.parts) < 2:
        return False
    if rel.parts[0] in NOT_RECIPE_FOLDERS or any(p.startswith(".") for p in rel.parts):
        return False
    return not path.name.startswith("_")


def list_all_recipe_paths(root: Path) -> list[Path]:
    out: list[Path] = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name.startswith(".") or folder.name in NOT_RECIPE_FOLDERS:
            continue
        for p in sorted(folder.rglob("*.py")):
            if is_recipe_path(p, root):
                out.append(p)
    return out


def dep_base_name(spec: str) -> str:
    """Extract normalized package name from a PEP 508 dependency specifier."""
    head = spec.split(";", 1)[0].strip()
    m = re.match(r"^([A-Za-z0-9_.-]+)", head)
    return m.group(1).lower().replace("_", "-") if m else ""


def parse_pep723_header(text: str) -> HeaderResult:
    """Parse PEP 723 `# /// script` TOML metadata block without running code."""
    res = HeaderResult()
    starts = list(PEP723_START_RE.finditer(text))
    matches = [m for m in PEP723_BLOCK_RE.finditer(text) if m.group("type") == "script"]

    if not starts:
        res.errors.append((1, "missing PEP 723 `# /// script` metadata header"))
        return res
    if len(starts) > 1:
        line = text[: starts[1].start()].count("\n") + 1
        res.errors.append((line, "duplicate `# /// script` metadata block"))
    if not matches:
        line = text[: starts[0].start()].count("\n") + 1
        res.errors.append((line, "unclosed or malformed `# /// script` metadata block"))
        return res

    match = matches[0]
    res.block_start_line = text[: match.start()].count("\n") + 1
    body_lines = [line[2:] if line.startswith("# ") else line[1:] for line in match.group("content").splitlines()]
    raw_toml = "\n".join(body_lines)

    try:
        parsed = tomllib.loads(raw_toml)
    except tomllib.TOMLDecodeError as exc:
        res.errors.append((res.block_start_line, f"invalid TOML in PEP 723 header: {exc}"))
        return res

    if not isinstance(parsed, dict):
        res.errors.append((res.block_start_line, "PEP 723 header must be a TOML table"))
        return res

    res.data = parsed

    req_py = parsed.get("requires-python")
    if req_py is not None and (not isinstance(req_py, str) or not req_py.strip()):
        res.errors.append((res.block_start_line, "`requires-python` must be a nonempty string"))

    deps = parsed.get("dependencies")
    if deps is None:
        res.dependencies = []
    elif not isinstance(deps, list) or not all(isinstance(d, str) for d in deps):
        res.errors.append((res.block_start_line, "`dependencies` must be a list of strings"))
    else:
        res.dependencies = list(deps)
        res.dep_base_names = {dep_base_name(d) for d in deps if dep_base_name(d)}

    tool = parsed.get("tool")
    if tool is not None:
        if not isinstance(tool, dict):
            res.errors.append((res.block_start_line, "`[tool]` must be a TOML table"))
            return res
        hf_jobs = tool.get("hf-jobs")
        if hf_jobs is not None:
            if not isinstance(hf_jobs, dict):
                res.errors.append((res.block_start_line, "`[tool.hf-jobs]` must be a TOML table"))
            else:
                res.hf_jobs = hf_jobs
        uv_scripts = tool.get("uv-scripts")
        if uv_scripts is not None:
            if not isinstance(uv_scripts, dict):
                res.errors.append((res.block_start_line, "`[tool.uv-scripts]` must be a TOML table"))
            else:
                res.uv_scripts = uv_scripts
    return res


def parse_comment_ignores(text: str) -> tuple[set[str], dict[int, set[str]]]:
    """Extract `# uvj: ignore=UVJ003,...` directives strictly from real Python comments."""
    file_ignores: set[str] = set()
    line_ignores: dict[int, set[str]] = {}
    lines = text.splitlines()
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError):
        return file_ignores, line_ignores

    for tok_type, tok_str, (lineno, _), _, _ in tokens:
        if tok_type != tokenize.COMMENT:
            continue
        m = IGNORE_COMMENT_RE.search(tok_str)
        if not m:
            continue
        codes = {c.strip().upper() for c in m.group(1).split(",") if c.strip()}
        if not codes:
            continue
        line_text = lines[lineno - 1] if 0 < lineno <= len(lines) else ""
        if line_text.lstrip().startswith("#"):
            file_ignores.update(codes)
        else:
            line_ignores.setdefault(lineno, set()).update(codes)
    return file_ignores, line_ignores


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _const_str(node: ast.AST) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _is_hf_jobs_submit_cmd(node: ast.AST) -> bool:
    """True when `node` is a list/tuple command literal invoking a job submission subcommand."""
    if not isinstance(node, (ast.List, ast.Tuple)) or len(node.elts) < 3:
        return False
    first = _const_str(node.elts[0])
    second = _const_str(node.elts[1])
    third = _const_str(node.elts[2])
    if first != "hf" or second != "jobs" or third not in HF_JOBS_SUBMIT_SUBCOMMANDS:
        return False
    if third == "uv":
        return len(node.elts) >= 4 and _const_str(node.elts[3]) == "run"
    if third == "scheduled":
        if len(node.elts) >= 4 and _const_str(node.elts[3]) == "run":
            return True
        return len(node.elts) >= 5 and _const_str(node.elts[3]) == "uv" and _const_str(node.elts[4]) == "run"
    return True


def parse_recipe(path: Path, *, root: Path | None = None) -> ParsedRecipe:
    """Parse a recipe script cleanly via PEP 723 TOML + Python AST."""
    rel = str(path.relative_to(root)) if root is not None and path.is_relative_to(root) else str(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    header = parse_pep723_header(text)
    parsed = ParsedRecipe(path=path, rel_path=rel, header=header)

    try:
        tree = ast.parse(text, filename=rel)
    except (SyntaxError, ValueError) as exc:
        lineno = getattr(exc, "lineno", None) or 1
        msg = getattr(exc, "msg", None) or str(exc)
        parsed.syntax_error = (lineno, msg)
        return parsed

    parsed.ignored_file_codes, parsed.ignored_line_codes = parse_comment_ignores(text)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".", 1)[0]
                parsed.imported_roots.add(root_pkg)
                if root_pkg in ENGINE_PKG_NAMES:
                    parsed.engine_refs.add(root_pkg)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_pkg = node.module.split(".", 1)[0]
            parsed.imported_roots.add(root_pkg)
            if root_pkg in ENGINE_PKG_NAMES:
                parsed.engine_refs.add(root_pkg)
        elif isinstance(node, ast.List | ast.Tuple):
            if _is_hf_jobs_submit_cmd(node):
                parsed.is_local_launcher = True
        elif isinstance(node, ast.Call):
            cname = _call_name(node)

            if cname == "add_argument":
                for arg in node.args:
                    s = _const_str(arg)
                    if s and s.startswith("-"):
                        parsed.cli_flags.append((node.lineno, s))

            # `saturate` engine references: `engine="vllm"` / `engine("sglang")` / `vllm_server(...)`
            if cname in ("vllm_server", "sglang_server"):
                parsed.engine_refs.add("vllm" if cname == "vllm_server" else "sglang")
            if cname == "engine" and node.args:
                eng = _const_str(node.args[0])
                if eng in ENGINE_PKG_NAMES:
                    parsed.engine_refs.add(eng)
            for kw in node.keywords:
                if kw.arg == "engine":
                    eng = _const_str(kw.value)
                    if eng in ENGINE_PKG_NAMES:
                        parsed.engine_refs.add(eng)

            if cname in ("run_job", "run_uv_job"):
                parsed.is_local_launcher = True

    if rel in LOCAL_ONLY_SCRIPTS:
        parsed.is_local_launcher = True
    if parsed.header.hf_jobs:
        parsed.is_local_launcher = False

    return parsed
