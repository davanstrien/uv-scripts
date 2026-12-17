"""Unit tests for tools/lint-recipes.py."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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
    _ = (Engine, pump, read_output)
"""


class LintRecipesTests(unittest.TestCase):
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
        codes = {d.code for d in diags2}
        self.assertIn("UVJ007", codes)

    def test_flag_collision_detected_and_suppressed(self) -> None:
        src = CLEAN_SATURATE_SCRIPT.replace(
            'p.add_argument("--retry-errors", action="store_true")',
            'p.add_argument("--retry-errors", action="store_true")\n    p.add_argument("--dry-run", action="store_true")',
        )
        diags, _ = self._lint("ocr/collide.py", src)
        self.assertTrue(any(d.code == "UVJ003" and "--dry-run" in d.message for d in diags))

        suppressed = "# uvj: ignore=UVJ003\n" + src
        diags2, _ = self._lint("ocr/collide.py", suppressed)
        self.assertFalse(any(d.code == "UVJ003" for d in diags2))

    def test_local_launcher_exempt_from_cli_flag_collision(self) -> None:
        src = """\
# /// script
# dependencies = ["huggingface-hub>=1.20"]
# ///
import argparse
from huggingface_hub import run_uv_job

p = argparse.ArgumentParser()
p.add_argument("--flavor", default="a10g-small")
p.add_argument("--timeout", default="1h")
run_uv_job("foo.py")
"""
        diags, _ = self._lint("embeddings/launch-fleet.py", src)
        self.assertEqual(diags, [])

    def test_private_missing_and_fail_closed_warn(self) -> None:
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
        diags, _ = self._lint("classification/demo.py", no_priv)
        self.assertTrue(any(d.code == "UVJ004" and d.severity == "error" for d in diags))

        weak_priv = no_priv.replace(
            'p.add_argument("--max-samples", type=int)',
            'p.add_argument("--max-samples", type=int)\np.add_argument("--private", action="store_true")',
        )
        diags2, _ = self._lint("classification/demo.py", weak_priv)
        self.assertTrue(any(d.code == "UVJ004" and d.severity == "warn" for d in diags2))

    def test_invalid_flavor_and_unknown_key(self) -> None:
        src = CLEAN_SATURATE_SCRIPT.replace('flavor = "a10g-small"', 'flavor = "h100"\n# bogus = 1')
        diags, _ = self._lint("ocr/bad_flavor.py", src)
        msgs = [d.message for d in diags if d.code == "UVJ002" and d.severity == "error"]
        self.assertEqual(len(msgs), 2)

    def test_low_avail_flavor_warns_without_scheduling_timeout(self) -> None:
        src = CLEAN_SATURATE_SCRIPT.replace('flavor = "a10g-small"', 'flavor = "l4x1"')
        diags, _ = self._lint("ocr/low.py", src)
        self.assertTrue(any(d.code == "UVJ002" and "scheduling_timeout" in d.message for d in diags))

        with_sched = src.replace('timeout = "2h"', 'timeout = "2h"\n# scheduling_timeout = "10m"')
        diags2, _ = self._lint("ocr/low.py", with_sched)
        self.assertFalse(any(d.code == "UVJ002" for d in diags2))

    def test_old_saturate_and_enforce_eager_on_ocr(self) -> None:
        src = CLEAN_SATURATE_SCRIPT.replace("saturate[hf]==0.3.7", "saturate[hf]==0.3.4") + '\nARGS = ["--enforce-eager"]\n'
        diags, _ = self._lint("ocr/lighton.py", src)
        codes = {d.code for d in diags}
        self.assertIn("UVJ006", codes)
        self.assertIn("UVJ008", codes)

    def test_vllm_without_image_errors(self) -> None:
        src = """\
# /// script
# dependencies = ["vllm", "saturate[hf]==0.3.7"]
#
# [tool.hf-jobs]
# flavor = "a10g-small"
# timeout = "1h"
# ///
import argparse
import vllm
from saturate import read_output
p = argparse.ArgumentParser()
p.add_argument("--max-samples", type=int)
p.add_argument("--retry-errors", action="store_true")
_ = (vllm, read_output)
"""
        diags, _ = self._lint("ocr/no_img.py", src)
        self.assertTrue(any(d.code == "UVJ007" and d.severity == "error" for d in diags))

    def test_raw_accelerator_in_provenance_stamp_warns(self) -> None:
        src = CLEAN_SATURATE_SCRIPT + '\nCARD = f"## Reproduction\\nhf jobs uv run --flavor {ACCELERATOR}"\n'
        diags, _ = self._lint("ocr/stamp.py", src)
        self.assertTrue(any(d.code == "UVJ011" for d in diags))


if __name__ == "__main__":
    unittest.main()
