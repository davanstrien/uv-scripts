#!/usr/bin/env python3
"""Unit tests for tools/recipe_parser.py, tools/lint-recipes.py, and PR CI workflow coverage."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import recipe_parser  # noqa: E402

_spec = importlib.util.spec_from_file_location("lint_recipes", TOOLS_DIR / "lint-recipes.py")
assert _spec is not None and _spec.loader is not None
lint_recipes = importlib.util.module_from_spec(_spec)
sys.modules["lint_recipes"] = lint_recipes
_spec.loader.exec_module(lint_recipes)


class LintRulesTests(unittest.TestCase):
    def _lint(self, rel: str, source: str, *, include_frozen: bool = False):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(source, encoding="utf-8")
            return lint_recipes.lint_script(p, root=root, include_frozen=include_frozen)

    def test_clean_saturate_script_passes_zero_diagnostics(self) -> None:
        src = """\
# /// script
# requires-python = ">=3.11"
# dependencies = ["saturate[hf]>=0.3.7", "huggingface-hub>=1.0"]
#
# [tool.hf-jobs]
# image = "cr.hf.co/vllm/vllm:v0.30.0"
# flavor = "a10g-small"
# timeout = "2h"
# ///
import argparse
from saturate import engine

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-samples", type=int)
    args = p.parse_args()
    _ = engine("vllm")
"""
        diags, skipped = self._lint("ocr/clean.py", src)
        self.assertFalse(skipped)
        self.assertEqual(diags, [])

    def test_malformed_header_types_requires_python_and_duplicate_blocks(self) -> None:
        bad_types = """\
# /// script
# requires-python = 311
# dependencies = "not-a-list"
# tool = "not-a-table"
# ///
print("hi")
"""
        diags, _ = self._lint("ocr/bad.py", bad_types)
        msgs = [d.message for d in diags if d.code == "UVJ001" and d.severity == "error"]
        self.assertTrue(any("requires-python" in m for m in msgs))
        self.assertTrue(any("dependencies" in m for m in msgs))
        self.assertTrue(any("[tool]" in m for m in msgs))

        dup_blocks = """\
# /// script
# dependencies = []
# ///
# /// script
# dependencies = []
# ///
"""
        diags_dup, _ = self._lint("ocr/dup.py", dup_blocks)
        self.assertTrue(any(d.code == "UVJ001" and "duplicate" in d.message for d in diags_dup))

    def test_malformed_indentation_emits_diagnostic_and_valid_json(self) -> None:
        bad_indent = """\
# /// script
# dependencies = []
# [tool.hf-jobs]
# flavor = "cpu-basic"
# ///
def f():
    x = 1
  y = 2
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "ocr/bad_indent.py"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(bad_indent, encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = lint_recipes.main(["--json", "--typecheck", str(p)], root=root)
            self.assertEqual(rc, 1)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["errors"], 1)
            self.assertEqual(payload["diagnostics"][0]["code"], "UVJ001")

    def test_invalid_flavor_unknown_key_and_hf_jobs_value_types(self) -> None:
        src = """\
# /// script
# dependencies = []
#
# [tool.hf-jobs]
# flavor = "not-a-flavor"
# timeout = true
# python = 312
# secrets = 42
# env = false
# volumes = "hf://buckets/a/b:/in"
# labels = { ok = 123 }
# bogus = 1
# ///
import argparse
p = argparse.ArgumentParser()
p.add_argument("--max-samples", type=int)
"""
        diags, _ = self._lint("ocr/sched.py", src)
        errs = [d.message for d in diags if d.code == "UVJ001" and d.severity == "error"]
        for needle in ("bogus", "flavor", "timeout", "python", "secrets", "env", "volumes", "labels"):
            self.assertTrue(any(needle in m for m in errs), f"missing UVJ001 error for {needle}: {errs}")

        # Secrets table (hardcoded values) is explicitly rejected
        secret_table = """\
# /// script
# dependencies = []
#
# [tool.hf-jobs]
# flavor = "cpu-basic"
# secrets = { HF_TOKEN = "hf_nope" }
# ///
import argparse
p = argparse.ArgumentParser()
p.add_argument("--max-samples", type=int)
"""
        diags_sec, _ = self._lint("ocr/sec.py", secret_table)
        self.assertTrue(any(d.code == "UVJ001" and "secrets" in d.message and "list" in d.message for d in diags_sec))

        # Integer seconds timeout + valid network/labels/volumes/secrets pass cleanly
        valid_full = """\
# /// script
# dependencies = []
#
# [tool.hf-jobs]
# flavor = "h200"
# timeout = 3600
# name = "my-job"
# namespace = "my-org"
# network_group = "g1"
# network_aliases = ["worker"]
# secrets = ["HF_TOKEN"]
# volumes = ["hf://buckets/org/b:/mnt:ro"]
# env = { FOO = "bar" }
# labels = { team = "ml" }
# ///
import argparse
p = argparse.ArgumentParser()
p.add_argument("--max-samples", type=int)
"""
        diags_ok, _ = self._lint("ocr/full_ok.py", valid_full)
        self.assertEqual(diags_ok, [])

    def test_empty_image_and_dockerhub_vllm_mirror_hint(self) -> None:
        for bad_img in ('""', '"   "'):
            src = f"""\
# /// script
# dependencies = ["vllm"]
#
# [tool.hf-jobs]
# image = {bad_img}
# flavor = "a10g-small"
# ///
import argparse
p = argparse.ArgumentParser()
p.add_argument("--max-samples", type=int)
"""
            diags, _ = self._lint("ocr/empty_img.py", src)
            self.assertTrue(any(d.code == "UVJ002" and d.severity == "error" for d in diags))
            self.assertTrue(any(d.code == "UVJ007" and d.severity == "error" for d in diags))

        dockerhub = """\
# /// script
# dependencies = ["vllm"]
#
# [tool.hf-jobs]
# image = "vllm/vllm-openai:v0.19.0"
# flavor = "a10g-small"
# ///
import argparse
p = argparse.ArgumentParser()
p.add_argument("--max-samples", type=int)
"""
        diags_dh, _ = self._lint("ocr/dh.py", dockerhub)
        self.assertTrue(any(d.code == "UVJ002" and d.severity == "warn" and "cr.hf.co" in d.message for d in diags_dh))
        self.assertFalse(any(d.code == "UVJ007" for d in diags_dh))

    def test_flag_collision_ast_only_and_comment_suppression(self) -> None:
        # String literal mention of `# uvj: ignore=UVJ003` must NOT suppress real collision
        fake_ignore = """\
# /// script
# dependencies = []
# [tool.hf-jobs]
# flavor = "cpu-basic"
# ///
DOC = "# uvj: ignore=UVJ003"
import argparse
p = argparse.ArgumentParser()
p.add_argument("--max-samples", type=int)
p.add_argument("--timeout", type=int)
"""
        diags, _ = self._lint("ocr/collide.py", fake_ignore)
        self.assertTrue(any(d.code == "UVJ003" and "--timeout" in d.message for d in diags))

        # Real inline comment suppresses UVJ003
        real_ignore = fake_ignore.replace('p.add_argument("--timeout", type=int)', 'p.add_argument("--timeout", type=int)  # uvj: ignore=UVJ003')
        diags2, _ = self._lint("ocr/collide_ok.py", real_ignore)
        self.assertFalse(any(d.code == "UVJ003" for d in diags2))

        # Flag mentioned only in docstring must NOT trigger UVJ003
        doc_only = """\
# /// script
# dependencies = []
# [tool.hf-jobs]
# flavor = "cpu-basic"
# ///
\"\"\"Example: hf jobs uv run --timeout 1h --image foo script.py\"\"\"
import argparse
p = argparse.ArgumentParser()
p.add_argument("--max-samples", type=int)
"""
        diags3, _ = self._lint("ocr/doc_only.py", doc_only)
        self.assertEqual(diags3, [])

    def test_uvj005_smoke_flags_ast_only(self) -> None:
        # Docstring mention of `--max-samples` does not satisfy UVJ005
        doc_mention = """\
# /// script
# dependencies = []
# [tool.hf-jobs]
# flavor = "cpu-basic"
# ///
\"\"\"Pass --max-samples 10\"\"\"
import argparse
p = argparse.ArgumentParser()
p.add_argument("--input")
"""
        diags, _ = self._lint("ocr/no_smoke.py", doc_mention)
        self.assertTrue(any(d.code == "UVJ005" for d in diags))

        with_max_videos = doc_mention + 'p.add_argument("--max-videos", type=int)\n'
        diags2, _ = self._lint("video/ok.py", with_max_videos)
        self.assertFalse(any(d.code == "UVJ005" for d in diags2))

    def test_uvj007_detects_saturate_engine_vllm_without_image(self) -> None:
        src = """\
# /// script
# dependencies = ["saturate[hf]>=0.3.7"]
# [tool.hf-jobs]
# flavor = "a10g-small"
# ///
import argparse
from saturate import vllm_server
p = argparse.ArgumentParser()
p.add_argument("--max-samples", type=int)
vllm_server("Qwen/Qwen4-35B-A3B-FP8")
"""
        diags, _ = self._lint("ocr/no_img.py", src)
        self.assertTrue(any(d.code == "UVJ007" and d.severity == "error" for d in diags))

    def test_local_launcher_requires_submission_subcommand_and_local_only_allowlist(self) -> None:
        # `hf jobs hardware`, `hf jobs uv --help`, and `hf jobs scheduled --help` are NOT launchers
        non_launcher = """\
# /// script
# dependencies = []
# ///
import subprocess
subprocess.run(["hf", "jobs", "hardware"])
subprocess.run(["hf", "jobs", "uv", "--help"])
subprocess.run(["hf", "jobs", "scheduled", "--help"])
"""
        diags, _ = self._lint("ocr/hw.py", non_launcher)
        self.assertTrue(any(d.code == "UVJ001" and "missing `[tool.hf-jobs]`" in d.message for d in diags))

        for cmd in (
            '["hf", "jobs", "uv", "run", "script.py"]',
            '["hf", "jobs", "scheduled", "run", "0 * * * *", "python"]',
            '["hf", "jobs", "scheduled", "uv", "run", "0 * * * *", "script.py"]',
        ):
            launcher = f"# /// script\n# dependencies = []\n# ///\nimport subprocess\nsubprocess.run({cmd})\n"
            diags_ok, _ = self._lint("ocr/launch.py", launcher)
            self.assertEqual(diags_ok, [])

        # Checked-in local-only utility `build-atlas/atlas-deploy.py` (--name) has zero UVJ003 false positives
        deploy_diags, _ = lint_recipes.lint_script(ROOT / "build-atlas/atlas-deploy.py", root=ROOT)
        self.assertEqual(deploy_diags, [])

    def test_frozen_script_skipped_by_default_and_checked_with_flag(self) -> None:
        src = """\
# /// script
# dependencies = ["vllm"]
#
# [tool.uv-scripts]
# maintenance = "frozen"
# ///
import argparse
p = argparse.ArgumentParser()
p.add_argument("--timeout", type=int)
"""
        diags, skipped = self._lint("ocr/old.py", src, include_frozen=False)
        self.assertTrue(skipped)
        self.assertEqual(diags, [])

        diags_inc, skipped_inc = self._lint("ocr/old.py", src, include_frozen=True)
        self.assertFalse(skipped_inc)
        self.assertTrue(any(d.code == "UVJ003" for d in diags_inc))
        self.assertTrue(any(d.code == "UVJ007" for d in diags_inc))


class SubprocessAndJsonTests(unittest.TestCase):
    def test_failed_uv_python_find_and_heavy_image_branch(self) -> None:
        pure_py = """\
# /// script
# dependencies = ["huggingface-hub"]
# [tool.hf-jobs]
# flavor = "cpu-basic"
# ///
x: int = 1
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "ocr/pure.py"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(pure_py, encoding="utf-8")
            parsed = recipe_parser.parse_recipe(p, root=root)

            ok_sync = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
            bad_find = subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="not found")
            with mock.patch("subprocess.run", side_effect=[ok_sync, bad_find]):
                diags, meta = lint_recipes.run_typecheck(parsed)
            self.assertEqual(meta["status"], "python-find-failed")
            self.assertTrue(any(d.code == "UVJ009" for d in diags))

            # Timeout on `uv python find --script` reports the actual command and 30s timeout
            py_timeout = subprocess.TimeoutExpired(cmd=["uv", "python", "find", "--script", str(p)], timeout=30)
            with mock.patch("subprocess.run", side_effect=[ok_sync, py_timeout]):
                diags_to, meta_to = lint_recipes.run_typecheck(parsed)
            self.assertEqual(meta_to["status"], "timeout")
            self.assertTrue(any("uv python find" in d.message and "30s" in d.message for d in diags_to))

        # Heavy GPU image skips `uv sync --script` and passes `--ignore unresolved-import`
        gpu_py = pure_py.replace('flavor = "cpu-basic"', 'image = "cr.hf.co/vllm/vllm:v0.30.0"\n# flavor = "a10g-small"')
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "ocr/gpu.py"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(gpu_py, encoding="utf-8")
            parsed = recipe_parser.parse_recipe(p, root=root)

            ok_ty = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
            with mock.patch("subprocess.run", return_value=ok_ty) as m_run:
                diags, meta = lint_recipes.run_typecheck(parsed)
            self.assertEqual(diags, [])
            self.assertEqual(meta["mode"], "local-partial-gpu-image")
            self.assertIn("--ignore", m_run.call_args[0][0])
            self.assertIn("unresolved-import", m_run.call_args[0][0])

    def test_missing_hf_and_uvx_become_diagnostics_and_uvj009_respects_ignore(self) -> None:
        src = """\
# /// script
# dependencies = []
# [tool.hf-jobs]
# flavor = "cpu-basic"
# ///
# uvj: ignore=UVJ009
import argparse
p = argparse.ArgumentParser()
p.add_argument("--max-samples", type=int)
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "ocr/ok.py"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(src, encoding="utf-8")
            with mock.patch("subprocess.run", side_effect=FileNotFoundError("missing")):
                diags, _ = lint_recipes.lint_script(p, root=root, dry_run=True)
                tc_diags, _ = lint_recipes.run_typecheck(recipe_parser.parse_recipe(p, root=root))
            self.assertTrue(any(d.code == "UVJ010" and "not found" in d.message for d in diags))
            self.assertEqual(tc_diags, [])


class GitDiscoveryAndRepoConsistencyTests(unittest.TestCase):
    def test_git_discovery_handles_renames_untracked_and_deletions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.check_call(["git", "init", "-q"], cwd=repo)
            subprocess.check_call(["git", "config", "user.email", "t@example.com"], cwd=repo)
            subprocess.check_call(["git", "config", "user.name", "Test"], cwd=repo)
            (repo / "ocr").mkdir()
            (repo / "ocr/a.py").write_text("# a\n", encoding="utf-8")
            (repo / "ocr/del.py").write_text("# del\n", encoding="utf-8")
            subprocess.check_call(["git", "add", "."], cwd=repo)
            subprocess.check_call(["git", "commit", "-q", "-m", "init"], cwd=repo)
            base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

            subprocess.check_call(["git", "mv", "ocr/a.py", "ocr/renamed.py"], cwd=repo)
            subprocess.check_call(["git", "rm", "-q", "ocr/del.py"], cwd=repo)
            (repo / "ocr/new.py").write_text("# new\n", encoding="utf-8")
            subprocess.check_call(["git", "add", "."], cwd=repo)
            subprocess.check_call(["git", "commit", "-q", "-m", "changes"], cwd=repo)

            found = lint_recipes.discover_scripts([], root=repo, base=base_sha)
            rels = [str(p.relative_to(repo)) for p in found]
            self.assertEqual(rels, ["ocr/new.py", "ocr/renamed.py"])

            (repo / "ocr/untracked.py").write_text("# u\n", encoding="utf-8")
            found_wt = lint_recipes.discover_scripts([], root=repo, base="WORKTREE")
            self.assertEqual([str(p.relative_to(repo)) for p in found_wt], ["ocr/untracked.py"])

    def test_ci_workflow_covers_all_mirrored_recipe_folders(self) -> None:
        wf_text = (ROOT / ".github/workflows/check-run-on-jobs.yml").read_text(encoding="utf-8")
        self.assertIn("'**/*.py'", wf_text)
        self.assertIn("'.github/workflows/sync-*.yml'", wf_text)
        sync_folders = {p.stem.removeprefix("sync-") for p in (ROOT / ".github/workflows").glob("sync-*.yml")}
        sync_folders -= recipe_parser.NOT_RECIPE_FOLDERS
        for folder in sorted(sync_folders):
            self.assertIn(f"'{folder}/**'", wf_text, f"PR workflow paths missing {folder}/**")

    def test_base_errors_and_whole_repo_smoke_no_crash(self) -> None:
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            self.assertEqual(lint_recipes.main(["--base", ""], root=ROOT), 2)
            self.assertEqual(lint_recipes.main(["--changed", "ocr/tesseract-ocr.py"], root=ROOT), 2)
            self.assertEqual(lint_recipes.main(["--base", "nonexistent-ref-xyz"], root=ROOT), 2)
            self.assertEqual(lint_recipes.main(["ocr/does-not-exist.py"], root=ROOT), 2)

        self.assertIn("agent-traces", recipe_parser.NOT_RECIPE_FOLDERS)

        for p in recipe_parser.list_all_recipe_paths(ROOT):
            diags, _ = lint_recipes.lint_script(p, root=ROOT)
            self.assertIsInstance(diags, list)


if __name__ == "__main__":
    unittest.main()
