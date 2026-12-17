"""Comprehensive unit & integration tests for tools/recipe_parser.py and tools/lint-recipes.py."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]

_PARSER_SPEC = importlib.util.spec_from_file_location("recipe_parser", ROOT / "tools" / "recipe_parser.py")
assert _PARSER_SPEC and _PARSER_SPEC.loader
recipe_parser = importlib.util.module_from_spec(_PARSER_SPEC)
sys.modules["recipe_parser"] = recipe_parser
_PARSER_SPEC.loader.exec_module(recipe_parser)

SPEC = importlib.util.spec_from_file_location("lint_recipes", ROOT / "tools" / "lint-recipes.py")
assert SPEC and SPEC.loader
lint_recipes = importlib.util.module_from_spec(SPEC)
sys.modules["lint_recipes"] = lint_recipes
SPEC.loader.exec_module(lint_recipes)


CLEAN_SATURATE_SCRIPT = """\
# /// script
# requires-python = ">=3.11"
# dependencies = ["saturate[hf]==0.3.7", "datasets>=5.0"]
#
# [tool.hf-jobs]
# image = "cr.hf.co/uv-scripts/cohere-transcribe-2-vllm:cohere-asr-v2"
# flavor = "a10g-small"
# timeout = "2h"
# secrets = ["HF_TOKEN"]
#
# [tool.uv-scripts]
# maintenance = "active"
# ///
import argparse
from huggingface_hub import HfApi
from saturate import Engine, pump, read_output

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--private", action="store_true")
    p.add_argument("--max-samples", type=int)
    p.add_argument("--retry-errors", action="store_true")
    args = p.parse_args()
    api = HfApi()
    api.create_repo("user/out", repo_type="dataset", private=args.private, exist_ok=True)
    if args.private and api.dataset_info("user/out").private is not True:
        raise SystemExit("not private")
    with Engine("org/model", engine="vllm") as ep:
        pump([], lambda r: r, lambda b: b, ep, "out", retry_errors=args.retry_errors)
    list(read_output("out"))
"""


class LintRulesTests(unittest.TestCase):
    def _lint(self, rel_path: str, content: str, **kwargs):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / rel_path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return lint_recipes.lint_script(p, root=root, **kwargs)

    def test_clean_saturate_script_passes_zero_diagnostics(self) -> None:
        diags, skipped = self._lint("transcription/clean.py", CLEAN_SATURATE_SCRIPT)
        self.assertFalse(skipped)
        self.assertEqual(diags, [])

    def test_frozen_script_skipped_by_default_and_checked_with_flag(self) -> None:
        src = """\
# /// script
# dependencies = ["vllm"]
#
# [tool.uv-scripts]
# maintenance = "frozen"
# ///
import vllm
"""
        diags, skipped = self._lint("ocr/old.py", src, include_frozen=False)
        self.assertTrue(skipped)
        self.assertEqual(diags, [])

        diags2, skipped2 = self._lint("ocr/old.py", src, include_frozen=True)
        self.assertFalse(skipped2)
        self.assertIn("UVJ007", {d.code for d in diags2})

    def test_malformed_header_types_requires_python_and_duplicate_blocks(self) -> None:
        cases = [
            "# /// script\n# dependencies = [42]\n# ///\nprint(1)\n",
            "# /// script\n# requires-python = 42\n# ///\nprint(1)\n",
            '# /// script\n# tool = "bad"\n# ///\nprint(1)\n',
            '# /// script\n# [tool.hf-jobs]\n# flavor = ["cpu-basic"]\n# image = 123\n# ///\nprint(1)\n',
            "# /// script\n# dependencies = []\n# ///\n# /// script\n# dependencies = []\n# ///\nprint(1)\n",
            "# /// script\n# dependencies = []\nprint(1)\n",
        ]
        for idx, src in enumerate(cases):
            with self.subTest(case=idx):
                diags, _ = self._lint("ocr/malformed.py", src)
                self.assertTrue(any(d.severity == "error" and d.code in ("UVJ001", "UVJ002") for d in diags))

    def test_malformed_indentation_emits_diagnostic_and_valid_json(self) -> None:
        bad_indent = "# /// script\n# dependencies = []\n# ///\nif True:\n    x = 1\n  y = 2\n"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "ocr" / "bad_indent.py"
            p.parent.mkdir(parents=True)
            p.write_text(bad_indent, encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = lint_recipes.main(["--json", "--typecheck", str(p)], root=root)
            self.assertEqual(rc, 1)
            data = json.loads(buf.getvalue())
            self.assertTrue(any(d["code"] == "UVJ001" and d["severity"] == "error" for d in data["diagnostics"]))

    def test_invalid_flavor_unknown_key_and_low_avail_scheduling_timeout(self) -> None:
        bad = CLEAN_SATURATE_SCRIPT.replace('flavor = "a10g-small"', 'flavor = "h100"\n# bogus = 1')
        diags, _ = self._lint("ocr/bad_flavor.py", bad)
        errs = [d for d in diags if d.code == "UVJ002" and d.severity == "error"]
        self.assertEqual(len(errs), 2)

        low = CLEAN_SATURATE_SCRIPT.replace('flavor = "a10g-small"', 'flavor = "l4x1"')
        diags2, _ = self._lint("ocr/low.py", low)
        self.assertTrue(any(d.code == "UVJ002" and "scheduling_timeout" in d.message for d in diags2))

        with_sched = low.replace('timeout = "2h"', 'timeout = "2h"\n# scheduling_timeout = "10m"')
        diags3, _ = self._lint("ocr/low_ok.py", with_sched)
        self.assertFalse(any(d.code == "UVJ002" for d in diags3))

    def test_empty_image_rejected_by_uvj002_and_uvj007(self) -> None:
        empty_img = CLEAN_SATURATE_SCRIPT.replace(
            'image = "cr.hf.co/uv-scripts/cohere-transcribe-2-vllm:cohere-asr-v2"',
            'image = "   "',
        )
        diags, _ = self._lint("ocr/empty_img.py", empty_img)
        codes = {d.code for d in diags if d.severity == "error"}
        self.assertIn("UVJ002", codes)
        self.assertIn("UVJ007", codes)

    def test_flag_collision_ast_only_and_comment_suppression(self) -> None:
        commented = CLEAN_SATURATE_SCRIPT + '\n# p.add_argument("--timeout")\n"""p.add_argument("--flavor")"""\n'
        diags, _ = self._lint("ocr/commented_flag.py", commented)
        self.assertFalse(any(d.code == "UVJ003" for d in diags))

        bad = CLEAN_SATURATE_SCRIPT.replace(
            'p.add_argument("--retry-errors", action="store_true")',
            'p.add_argument("--retry-errors", action="store_true")\n    p.add_argument("--dry-run", action="store_true")',
        )
        diags2, _ = self._lint("ocr/collide.py", bad)
        self.assertTrue(any(d.code == "UVJ003" and "--dry-run" in d.message for d in diags2))

        in_docstring = '"""# uvj: ignore=UVJ003"""\n' + bad
        diags3, _ = self._lint("ocr/doc_ignore.py", in_docstring)
        self.assertTrue(any(d.code == "UVJ003" for d in diags3))

        in_comment = "# uvj: ignore=UVJ003\nCONST = 1\n" + bad
        diags4, _ = self._lint("ocr/real_ignore.py", in_comment)
        self.assertFalse(any(d.code == "UVJ003" for d in diags4))

    def test_local_launcher_requires_submission_subcommand(self) -> None:
        monitor_only = """\
# /// script
# dependencies = []
# ///
import argparse, subprocess
p = argparse.ArgumentParser()
p.add_argument('--timeout')
subprocess.run(['hf', 'jobs', 'ps'])
"""
        diags, _ = self._lint("jobs-utils/monitor.py", monitor_only)
        self.assertTrue(any(d.code == "UVJ003" for d in diags))

        launcher = monitor_only.replace("'ps'", "'uv', 'run', 'foo.py'")
        diags2, _ = self._lint("embeddings/launcher.py", launcher)
        self.assertEqual(diags2, [])

    def test_uvj004_repo_writers_hf_datasets_uri_buckets_and_real_verification(self) -> None:
        # Missing --private on create_repo -> error
        no_priv = """\
# /// script
# dependencies = ["huggingface-hub"]
#
# [tool.hf-jobs]
# flavor = "a10g-small"
# timeout = "1h"
# ///
import argparse
from huggingface_hub import HfApi
p = argparse.ArgumentParser()
p.add_argument("--max-samples", type=int)
HfApi().create_repo("u/d", repo_type="dataset")
"""
        diags, _ = self._lint("classification/no_priv.py", no_priv)
        self.assertTrue(any(d.code == "UVJ004" and d.severity == "error" for d in diags))

        # `if args.private:` alone is NOT fail-closed verification -> warn
        weak_priv = no_priv.replace(
            'p.add_argument("--max-samples", type=int)',
            'p.add_argument("--max-samples", type=int)\np.add_argument("--private", action="store_true")',
        ) + "\nargs = p.parse_args()\nif args.private:\n    print('flag set')\n"
        diags_w, _ = self._lint("classification/weak_priv.py", weak_priv)
        self.assertTrue(any(d.code == "UVJ004" and d.severity == "warn" for d in diags_w))

        # Real `dataset_info` + `if not info.private: raise SystemExit` -> PASS
        strong_priv = weak_priv + "\ninfo = HfApi().dataset_info('u/d')\nif not info.private:\n    raise SystemExit('public')\n"
        diags_s, _ = self._lint("classification/strong_priv.py", strong_priv)
        self.assertFalse(any(d.code == "UVJ004" for d in diags_s))

        # Filesystem `hf://datasets/` sink without `--private` (like unlimited-ocr2.py) -> error
        fs_writer = """\
# /// script
# dependencies = ["saturate[hf]==0.3.7"]
#
# [tool.hf-jobs]
# image = "lmsysorg/sglang:v0.5.20-cu130"
# flavor = "a10g-small"
# timeout = "2h"
# ///
import argparse
from saturate import Engine, pump, read_output
p = argparse.ArgumentParser()
p.add_argument("--max-samples", type=int)
p.add_argument("--retry-errors", action="store_true")
out = f"hf://datasets/u/d/data" if True else "local_out"
with Engine("org/m", engine="sglang") as ep:
    pump([], lambda r: r, lambda b: b, ep, out)
list(read_output(out))
"""
        diags_fs, _ = self._lint("ocr/fs_writer.py", fs_writer)
        self.assertTrue(any(d.code == "UVJ004" and d.severity == "error" for d in diags_fs))

        # Bucket-only script mentioning push_to_hub() in docstring -> NO UVJ004
        bucket_doc = '''\
# /// script
# dependencies = ["huggingface-hub"]
#
# [tool.hf-jobs]
# flavor = "a10g-small"
# timeout = "1h"
# ///
"""Unlike push_to_hub(), writes to a private bucket."""
import argparse
from huggingface_hub import HfApi
p = argparse.ArgumentParser()
p.add_argument("--max-samples", type=int)
HfApi().create_bucket("u/b", private=True, exist_ok=True)
'''
        diags_b, _ = self._lint("object-detection/bucket_only.py", bucket_doc)
        self.assertFalse(any(d.code == "UVJ004" for d in diags_b))

        # Bucket-only script using dataset.push_to_hub("buckets/...") (like optimize-parquet.py) -> NO UVJ004
        bucket_push = """\
# /// script
# dependencies = ["datasets"]
#
# [tool.hf-jobs]
# flavor = "cpu-upgrade"
# timeout = "1h"
# ///
import argparse
p = argparse.ArgumentParser()
p.add_argument("--max-samples", type=int)
ds.push_to_hub(f"buckets/{out_bucket}/data")
"""
        diags_bp, _ = self._lint("data-processing/opt.py", bucket_push)
        self.assertFalse(any(d.code == "UVJ004" for d in diags_bp))

        # Mixed conditional destination (`buckets/...` or `org/dataset`) MUST still trigger UVJ004
        mixed_push = bucket_push.replace(
            'ds.push_to_hub(f"buckets/{out_bucket}/data")',
            'ds.push_to_hub(f"buckets/{out_bucket}/data" if use_bucket else "org/dataset")',
        )
        diags_mp, _ = self._lint("data-processing/mixed.py", mixed_push)
        self.assertTrue(any(d.code == "UVJ004" and d.severity == "error" for d in diags_mp))

    def test_uvj005_smoke_flags_ast_only(self) -> None:
        with_max_videos = CLEAN_SATURATE_SCRIPT.replace("--max-samples", "--max-videos")
        diags, _ = self._lint("video/marlin.py", with_max_videos)
        self.assertEqual(diags, [])

        fake_limit = CLEAN_SATURATE_SCRIPT.replace("--max-samples", "--limit-mm-per-prompt")
        diags2, _ = self._lint("ocr/no_cap.py", fake_limit)
        self.assertTrue(any(d.code == "UVJ005" for d in diags2))

    def test_uvj006_combined_specifiers_and_executable_read_output(self) -> None:
        self.assertFalse(lint_recipes.saturate_spec_allows_below_min("saturate[hf]!=0.3.4,>=0.3.7"))
        self.assertFalse(lint_recipes.saturate_spec_allows_below_min("saturate[hf]>=0.3.4,==0.3.7"))
        self.assertTrue(lint_recipes.saturate_spec_allows_below_min("saturate[hf]<0.3.7"))
        self.assertTrue(lint_recipes.saturate_spec_allows_below_min("saturate[hf]<=0.3.7"))
        self.assertTrue(lint_recipes.saturate_spec_allows_below_min("saturate[hf]>0.3.6"))
        self.assertTrue(lint_recipes.saturate_spec_allows_below_min("saturate[hf]==0.3.5"))
        self.assertTrue(lint_recipes.saturate_spec_allows_below_min("saturate[hf]>=0.3.4,<0.4.0"))

        no_call = CLEAN_SATURATE_SCRIPT.replace('list(read_output("out"))', '"""read_output("out")"""')
        diags, _ = self._lint("transcription/no_read.py", no_call)
        self.assertTrue(any(d.code == "UVJ006" and "read_output" in d.message for d in diags))

    def test_uvj007_detects_saturate_engine_vllm_without_image(self) -> None:
        no_img = CLEAN_SATURATE_SCRIPT.replace(
            '# image = "cr.hf.co/uv-scripts/cohere-transcribe-2-vllm:cohere-asr-v2"\n', ""
        )
        diags, _ = self._lint("ocr/sat_no_img.py", no_img)
        self.assertTrue(any(d.code == "UVJ007" and d.severity == "error" for d in diags))

    def test_uvj008_model_size_boundaries_and_comments(self) -> None:
        eleven_b = CLEAN_SATURATE_SCRIPT + '\nMODEL = "org/model-11B"\nARGS = ["--enforce-eager"]\n'
        diags, _ = self._lint("vllm/eleven_b.py", eleven_b)
        self.assertFalse(any(d.code == "UVJ008" for d in diags))

        one_five_b = CLEAN_SATURATE_SCRIPT + '\nMODEL = "org/model-1.5B"\nARGS = ["--enforce-eager"]\n'
        diags2, _ = self._lint("vllm/small.py", one_five_b)
        self.assertTrue(any(d.code == "UVJ008" for d in diags2))

    def test_uvj011_requires_actual_job_id_gate_not_mere_mention(self) -> None:
        # Mere mention of HF_JOB_ID with unconditional claim MUST warn
        unconditional = CLEAN_SATURATE_SCRIPT + '\n_ = os.environ.get("HF_JOB_ID")\nCARD = "Produced on [Hugging Face Jobs]"\n'
        diags, _ = self._lint("ocr/uncond.py", unconditional)
        self.assertTrue(any(d.code == "UVJ011" and "HF_JOB_ID" in d.message for d in diags))

        # Properly gated via conditional expression -> PASS
        gated = (
            CLEAN_SATURATE_SCRIPT
            + '\non_jobs = os.environ.get("HF_JOB_ID") is not None\n'
            + 'origin = "Produced on [Hugging Face Jobs]" if on_jobs else "Generated"\n'
        )
        diags2, _ = self._lint("ocr/gated.py", gated)
        self.assertFalse(any(d.code == "UVJ011" for d in diags2))

        raw_acc = CLEAN_SATURATE_SCRIPT + '\nCARD = f"## Reproduction\\nhf jobs uv run --flavor {ACCELERATOR}"\n'
        diags3, _ = self._lint("ocr/acc.py", raw_acc)
        self.assertTrue(any(d.code == "UVJ011" and "ACCELERATOR" in d.message for d in diags3))


class SubprocessAndJsonTests(unittest.TestCase):
    def test_missing_hf_and_uvx_become_diagnostics_and_uvj009_respects_ignore(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "ocr" / "clean.py"
            p.parent.mkdir(parents=True)
            p.write_text(CLEAN_SATURATE_SCRIPT, encoding="utf-8")

            with mock.patch.object(subprocess, "run", side_effect=FileNotFoundError(2, "No such file", "hf")):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = lint_recipes.main(["--dry-run", "--typecheck", "--json", str(p)], root=root)
                self.assertEqual(rc, 1)
                data = json.loads(buf.getvalue())
                codes = {d["code"] for d in data["diagnostics"]}
                self.assertIn("UVJ010", codes)
                self.assertIn("UVJ009", codes)

            # With `# uvj: ignore=UVJ009`, typecheck error is suppressed
            p.write_text("# uvj: ignore=UVJ009\n" + CLEAN_SATURATE_SCRIPT, encoding="utf-8")
            with mock.patch.object(subprocess, "run", side_effect=FileNotFoundError(2, "No such file", "uv")):
                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    rc2 = lint_recipes.main(["--typecheck", "--json", str(p)], root=root)
                self.assertEqual(rc2, 0)
                data2 = json.loads(buf2.getvalue())
                self.assertEqual(data2["errors"], 0)

    def test_failed_uv_python_find_and_heavy_image_branch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Pure-Python script where `uv sync` succeeds and `uv python find` fails
            p1 = root / "transcription" / "pure.py"
            p1.parent.mkdir(parents=True)
            p1.write_text(CLEAN_SATURATE_SCRIPT, encoding="utf-8")

            ok_proc = subprocess.CompletedProcess([], 0, "", "")
            fail_proc = subprocess.CompletedProcess([], 1, "", "python not found")
            with mock.patch.object(subprocess, "run", side_effect=[ok_proc, fail_proc]):
                parsed = recipe_parser.parse_recipe(p1, root=root)
                diags, info = lint_recipes.run_typecheck(parsed)
                self.assertEqual(info["rc"], 1)
                self.assertTrue(any(d.code == "UVJ009" and "uv python find" in d.message for d in diags))

            # Heavy-image script invokes `uvx ty check --ignore import-not-found` without unsafe shell commands
            p2 = root / "ocr" / "heavy.py"
            p2.parent.mkdir(parents=True)
            p2.write_text(CLEAN_SATURATE_SCRIPT + "\nimport torch\n", encoding="utf-8")
            with mock.patch.object(subprocess, "run", return_value=ok_proc) as mrun:
                parsed2 = recipe_parser.parse_recipe(p2, root=root)
                diags2, info2 = lint_recipes.run_typecheck(parsed2)
                self.assertEqual(diags2, [])
                self.assertEqual(info2["mode"], "container-local")
                self.assertNotIn("in_image_jobs_command", info2)
                called_args = mrun.call_args[0][0]
                self.assertEqual(called_args[:5], ["uvx", "ty", "check", "--ignore", "import-not-found"])


class GitDiscoveryAndRepoConsistencyTests(unittest.TestCase):
    def _git(self, cwd: Path, *args: str) -> None:
        subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True)

    def test_git_discovery_handles_renames_untracked_and_deletions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            self._git(repo, "init")
            self._git(repo, "config", "user.email", "test@example.com")
            self._git(repo, "config", "user.name", "Test")
            (repo / "ocr").mkdir()
            (repo / "ocr" / "a.py").write_text(CLEAN_SATURATE_SCRIPT, encoding="utf-8")
            (repo / "ocr" / "to_delete.py").write_text(CLEAN_SATURATE_SCRIPT, encoding="utf-8")
            self._git(repo, "add", ".")
            self._git(repo, "commit", "-m", "init")
            base_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

            self._git(repo, "mv", "ocr/a.py", "ocr/b.py")
            (repo / "ocr" / "b.py").write_text(CLEAN_SATURATE_SCRIPT + "\n# edited\n", encoding="utf-8")
            self._git(repo, "rm", "ocr/to_delete.py")
            (repo / "dataset-stats").mkdir()
            (repo / "dataset-stats" / "s.py").write_text(CLEAN_SATURATE_SCRIPT, encoding="utf-8")
            self._git(repo, "add", ".")
            self._git(repo, "commit", "-m", "rename and add")

            found_pr = [str(p.relative_to(repo)) for p in lint_recipes.discover_scripts([], root=repo, base=base_sha)]
            self.assertEqual(found_pr, ["dataset-stats/s.py", "ocr/b.py"])

            (repo / "jobs-utils").mkdir()
            (repo / "jobs-utils" / "new_tool.py").write_text(CLEAN_SATURATE_SCRIPT, encoding="utf-8")
            found_wt = [str(p.relative_to(repo)) for p in lint_recipes.discover_scripts([], root=repo, base="WORKTREE")]
            self.assertEqual(found_wt, ["jobs-utils/new_tool.py"])

    def test_ci_workflow_covers_all_mirrored_recipe_folders(self) -> None:
        wf_text = (ROOT / ".github" / "workflows" / "check-run-on-jobs.yml").read_text(encoding="utf-8")
        wf_folders = set(re.findall(r"-\s*'([a-z0-9-]+)/\*\*'", wf_text))
        sync_folders = {
            p.stem.removeprefix("sync-")
            for p in (ROOT / ".github" / "workflows").glob("sync-*.yml")
        } - {"run-on-jobs", "org-card"}
        missing = sorted(sync_folders - wf_folders)
        self.assertEqual(missing, [], f"check-run-on-jobs.yml missing synced recipe folders: {missing}")

        for folder in sorted(sync_folders):
            self.assertNotIn(folder, recipe_parser.NOT_RECIPE_FOLDERS)

    def test_base_errors_and_whole_repo_smoke_no_crash(self) -> None:
        # Empty --base and conflicting flags exit cleanly with rc=2 (never lint whole repo)
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            self.assertEqual(lint_recipes.main(["--base", ""], root=ROOT), 2)
            self.assertEqual(lint_recipes.main(["--changed", "ocr/tesseract-ocr.py"], root=ROOT), 2)
            self.assertEqual(lint_recipes.main(["--base", "nonexistent-ref-xyz"], root=ROOT), 2)

        # Agent-traces local scripts are excluded from HF Jobs recipe discovery
        self.assertIn("agent-traces", recipe_parser.NOT_RECIPE_FOLDERS)

        # Smoke-lint every checked-in recipe in the repo without raising any uncaught exception
        for p in recipe_parser.list_all_recipe_paths(ROOT):
            diags, _ = lint_recipes.lint_script(p, root=ROOT)
            self.assertIsInstance(diags, list)


if __name__ == "__main__":
    unittest.main()
