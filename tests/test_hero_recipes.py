#!/usr/bin/env python3
"""Regression tests for hero recipe privacy guards, repair routing, and pure-Python typecheck."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent


def _load_script(rel_path: str, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_fake_hub_modules(api_cls: type) -> dict[str, types.ModuleType]:
    class RepositoryNotFoundError(Exception):
        pass

    class GatedRepoError(RepositoryNotFoundError):
        pass

    class BucketNotFoundError(Exception):
        pass

    hub = types.ModuleType("huggingface_hub")
    setattr(hub, "HfApi", api_cls)
    errs = types.ModuleType("huggingface_hub.errors")
    setattr(errs, "RepositoryNotFoundError", RepositoryNotFoundError)
    setattr(errs, "GatedRepoError", GatedRepoError)
    setattr(errs, "BucketNotFoundError", BucketNotFoundError)
    return {"huggingface_hub": hub, "huggingface_hub.errors": errs}


class UnlimitedOcr2RoutingAndPrivacyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_script("ocr/unlimited-ocr2-saturate.py", "unlimited_ocr2_sat_test")

    def test_root_bucket_or_dataset_named_data_never_escapes_target(self) -> None:
        cases = [
            ("hf://buckets/org/data", "hf://buckets/org/data", "hf://buckets/org/data/repairs", ("bucket", "org/data")),
            ("hf://buckets/org/data/", "hf://buckets/org/data/", "hf://buckets/org/data/repairs", ("bucket", "org/data")),
            ("hf://datasets/org/data", "hf://datasets/org/data", "hf://datasets/org/data/repairs", ("dataset", "org/data")),
            ("hf://datasets/org/data/", "hf://datasets/org/data/", "hf://datasets/org/data/repairs", ("dataset", "org/data")),
            ("hf://buckets/org/b/data", "hf://buckets/org/b/data", "hf://buckets/org/b/repairs", ("bucket", "org/b")),
            ("hf://buckets/org/b/data/", "hf://buckets/org/b/data/", "hf://buckets/org/b/repairs", ("bucket", "org/b")),
            ("org/my-ds", "hf://datasets/org/my-ds/data", "hf://datasets/org/my-ds/repairs", ("dataset", "org/my-ds")),
        ]
        for raw, exp_out, exp_rep, exp_target in cases:
            with self.subTest(raw=raw):
                _, out, rep = self.mod.resolve_output_paths(raw)
                self.assertEqual(out, exp_out)
                self.assertEqual(rep, exp_rep)
                self.assertEqual(self.mod.hub_target(out), exp_target)
                self.assertEqual(self.mod.hub_target(rep), exp_target)

    def test_private_guard_creates_and_verifies_missing_and_rejects_gated_and_public(self) -> None:
        events: list[tuple[str, str]] = []

        class FakeInfo:
            def __init__(self, private: bool) -> None:
                self.private = private

        state: dict[str, Any] = {"datasets": {}, "buckets": {}}

        class FakeApi:
            def __init__(self, token: str | None = None) -> None:
                self.token = token

            def dataset_info(self, repo: str) -> FakeInfo:
                val = state["datasets"].get(repo)
                if val == "gated":
                    raise fake_mods["huggingface_hub.errors"].GatedRepoError("gated")
                if val is None:
                    raise fake_mods["huggingface_hub.errors"].RepositoryNotFoundError("missing")
                return FakeInfo(bool(val))

            def create_repo(self, repo: str, *, repo_type: str, private: bool, exist_ok: bool) -> None:
                events.append(("create_repo", repo))
                if repo not in state["datasets"]:
                    state["datasets"][repo] = private

            def bucket_info(self, bucket: str) -> FakeInfo:
                val = state["buckets"].get(bucket)
                if val is None:
                    raise fake_mods["huggingface_hub.errors"].BucketNotFoundError("missing")
                return FakeInfo(bool(val))

            def create_bucket(self, bucket: str, *, private: bool, exist_ok: bool) -> None:
                events.append(("create_bucket", bucket))
                if bucket not in state["buckets"]:
                    state["buckets"][bucket] = private

        fake_mods = _make_fake_hub_modules(FakeApi)

        with mock.patch.dict(sys.modules, fake_mods):
            # Missing dataset -> created private & re-verified
            self.mod.ensure_private_output("hf://datasets/org/new-ds/data", "hf://datasets/org/new-ds/repairs")
            self.assertIn(("create_repo", "org/new-ds"), events)

            # Missing bucket named `data` -> created private & re-verified
            self.mod.ensure_private_output("hf://buckets/org/data", "hf://buckets/org/data/repairs")
            self.assertIn(("create_bucket", "org/data"), events)

            # Existing public dataset -> refused
            state["datasets"]["org/pub"] = False
            with self.assertRaises(SystemExit):
                self.mod.ensure_private_output("hf://datasets/org/pub/data", "hf://datasets/org/pub/repairs")

            # GatedRepoError (subclass of RepositoryNotFoundError) MUST propagate, not trigger create_repo
            state["datasets"]["org/gated"] = "gated"
            with self.assertRaises(fake_mods["huggingface_hub.errors"].GatedRepoError):
                self.mod.ensure_private_output("hf://datasets/org/gated/data", "hf://datasets/org/gated/repairs")
            self.assertNotIn(("create_repo", "org/gated"), events)

            # Local path -> refused
            with self.assertRaises(SystemExit):
                self.mod.ensure_private_output("/tmp/out", "/tmp/out/repairs")


class HeroPrivacyAndConfigTagTests(unittest.TestCase):
    def test_lighton_and_cohere_and_qwen_create_and_verify_private_and_reject_gated(self) -> None:
        lighton = _load_script("ocr/lighton-ocr3-saturate.py", "lighton_ocr3_sat_test")
        cohere = _load_script("transcription/cohere-transcribe-2-saturate.py", "cohere_sat_test")
        qwen = _load_script("video/qwen38-caption.py", "qwen38_cap_test")

        # Qwen config_tag keeps legacy hash for default max_model_len (131072) and changes on override
        legacy = qwen.config_tag(model=qwen.MODEL, prompt="p", timestamps=False, thinking=False)
        override = qwen.config_tag(model=qwen.MODEL, prompt="p", timestamps=False, thinking=False, max_model_len=65536)
        self.assertNotEqual(legacy, override)

        state: dict[str, Any] = {"datasets": {"org/pub": False, "org/gated": "gated"}, "buckets": {}}
        created: list[str] = []

        class FakeInfo:
            def __init__(self, private: bool) -> None:
                self.private = private

        class FakeApi:
            def __init__(self, token: str | None = None) -> None:
                self.token = token

            def dataset_info(self, repo: str) -> FakeInfo:
                v = state["datasets"].get(repo)
                if v == "gated":
                    raise fake_mods["huggingface_hub.errors"].GatedRepoError("gated")
                if v is None:
                    raise fake_mods["huggingface_hub.errors"].RepositoryNotFoundError("missing")
                return FakeInfo(bool(v))

            def create_repo(self, repo: str, *, repo_type: str, private: bool, exist_ok: bool) -> None:
                created.append(f"ds:{repo}")
                state["datasets"].setdefault(repo, private)

            def bucket_info(self, bucket: str) -> FakeInfo:
                v = state["buckets"].get(bucket)
                if v is None:
                    raise fake_mods["huggingface_hub.errors"].BucketNotFoundError("missing")
                return FakeInfo(bool(v))

            def create_bucket(self, bucket: str, *, private: bool, exist_ok: bool) -> None:
                created.append(f"b:{bucket}")
                state["buckets"].setdefault(bucket, private)

        fake_mods = _make_fake_hub_modules(FakeApi)

        with mock.patch.dict(sys.modules, fake_mods):
            lighton.ensure_private_dataset("org/fresh-lighton")
            self.assertIn("ds:org/fresh-lighton", created)
            with self.assertRaises(fake_mods["huggingface_hub.errors"].GatedRepoError):
                lighton.ensure_private_dataset("org/gated")
            with self.assertRaises(SystemExit):
                lighton.ensure_private_dataset("org/pub")

            cohere.ensure_private_output("hf://buckets/org/fresh-bucket/out", False)
            self.assertIn("b:org/fresh-bucket", created)
            with self.assertRaises(SystemExit):
                cohere.ensure_private_output("/tmp/local-dir", False)

            qwen.ensure_private_output("hf://datasets/org/fresh-qwen/data")
            self.assertIn("ds:org/fresh-qwen", created)
            with self.assertRaises(SystemExit):
                qwen.ensure_private_output("org/bare-is-local")

    def test_compile_cache_setup_failure_fails_open_while_engine_error_propagates(self) -> None:
        """Verify the ExitStack compile_cache pattern in all 4 vLLM hero scripts fails open on cache error
        without swallowing Engine/pump exceptions, and passes save=False."""
        import ast

        vllm_scripts = (
            "ocr/lighton-ocr3-saturate.py",
            "transcription/cohere-transcribe-2-saturate.py",
            "embeddings/generate-embeddings-saturate.py",
            "video/qwen38-caption.py",
        )
        for rel in vllm_scripts:
            with self.subTest(script=rel):
                src = (ROOT / rel).read_text(encoding="utf-8")
                tree = ast.parse(src, filename=rel)
                # Confirm `compile_cache(..., save=False)` is called inside a try/except,
                # and `with Engine(...)` is NOT inside that same try body.
                cc_tries = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.Try):
                        calls = [
                            n for n in ast.walk(ast.Module(body=node.body, type_ignores=[]))
                            if isinstance(n, ast.Call)
                        ]
                        cc_calls = [
                            c for c in calls
                            if (isinstance(c.func, ast.Name) and c.func.id == "compile_cache")
                        ]
                        if cc_calls:
                            cc_tries.append((node, cc_calls))
                self.assertEqual(len(cc_tries), 1, f"{rel} should have exactly one fail-open compile_cache try block")
                try_node, cc_calls = cc_tries[0]
                for call in cc_calls:
                    save_kws = [kw for kw in call.keywords if kw.arg == "save"]
                    self.assertTrue(
                        save_kws and isinstance(save_kws[0].value, ast.Constant) and save_kws[0].value.value is False,
                        f"{rel} must pass save=False to compile_cache",
                    )
                # Engine(...) / pump(...) MUST NOT live inside the fail-open try body
                inner_names = {
                    n.func.id
                    for n in ast.walk(ast.Module(body=try_node.body, type_ignores=[]))
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                }
                self.assertNotIn("Engine", inner_names, f"{rel} wraps Engine inside fail-open compile_cache try!")
                self.assertNotIn("pump", inner_names, f"{rel} wraps pump inside fail-open compile_cache try!")


class PurePythonTypecheckSmokeTests(unittest.TestCase):
    def test_lint_recipes_typecheck_real_pure_python_pep723_script(self) -> None:
        tools_dir = ROOT / "tools"
        if str(tools_dir) not in sys.path:
            sys.path.insert(0, str(tools_dir))
        lint_recipes = _load_script("tools/lint-recipes.py", "lint_recipes_hero_smoke")
        recipe_parser = _load_script("tools/recipe_parser.py", "recipe_parser_hero_smoke")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "ocr/pure_smoke.py"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                "# /// script\n"
                '# requires-python = ">=3.11"\n'
                "# dependencies = []\n"
                "# [tool.hf-jobs]\n"
                '# flavor = "cpu-basic"\n'
                "# ///\n"
                "def add(a: int, b: int) -> int:\n"
                "    return a + b\n"
                "assert add(1, 2) == 3\n",
                encoding="utf-8",
            )
            parsed = recipe_parser.parse_recipe(p, root=root)
            diags, meta = lint_recipes.run_typecheck(parsed)
            self.assertEqual(meta["mode"], "pep723-uv-sync")
            self.assertEqual(diags, [], f"unexpected pure-python typecheck errors: {diags}")


if __name__ == "__main__":
    unittest.main()
