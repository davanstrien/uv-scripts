#!/usr/bin/env python3
"""Regression tests for hero recipe privacy guards, repair routing, and pure-Python typecheck."""

from __future__ import annotations

import ast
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
        ovis = _load_script("ocr/ovis-ocr2-saturate.py", "ovis_ocr2_sat_test")
        xiaomi = _load_script("ocr/xiaomi-ocr-0-saturate.py", "xiaomi_ocr0_sat_test")
        paddle_sat = _load_script("ocr/paddleocr-vl-1.8-saturate.py", "paddle_sat_test")
        granite = _load_script("ocr/granite-docling-v2-saturate.py", "granite_sat_test")
        hpd = _load_script("ocr/hpd-parsing-saturate.py", "hpd_sat_test")
        cohere = _load_script("transcription/cohere-transcribe-2-saturate.py", "cohere_sat_test")
        qwen = _load_script("video/qwen38-caption.py", "qwen38_cap_test")

        # Qwen build_config_tag keeps legacy hash for default max_model_len and changes on override
        legacy = qwen.config_tag(model=qwen.MODEL, prompt="p", timestamps=False, thinking=False)
        self.assertEqual(qwen.build_config_tag("p", False, False, qwen.DEFAULT_MAX_MODEL_LEN), legacy)
        self.assertNotEqual(qwen.build_config_tag("p", False, False, 65536), legacy)

        state: dict[str, Any] = {"datasets": {"org/pub": False, "org/gated": "gated", "org/priv": True}, "buckets": {}}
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
                if repo == "org/raced-public":
                    state["datasets"][repo] = False  # concurrent public creation beat us
                else:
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
            ovis.ensure_private_dataset("org/fresh-ovis")
            self.assertIn("ds:org/fresh-ovis", created)
            xiaomi.ensure_private_dataset("org/fresh-xiaomi")
            self.assertIn("ds:org/fresh-xiaomi", created)
            paddle_sat.ensure_private_output("hf://datasets/org/fresh-paddle/data")
            self.assertIn("ds:org/fresh-paddle", created)
            paddle_sat.ensure_private_output("hf://buckets/org/fresh-paddle-bkt/preds")
            self.assertIn("b:org/fresh-paddle-bkt", created)
            granite.ensure_private_output("hf://datasets/org/fresh-granite/data")
            self.assertIn("ds:org/fresh-granite", created)
            granite.ensure_private_output("hf://buckets/org/fresh-granite-bkt/preds")
            self.assertIn("b:org/fresh-granite-bkt", created)
            hpd.ensure_private_dataset("org/fresh-hpd")
            self.assertIn("ds:org/fresh-hpd", created)
            hpd.ensure_private_dataset("org/priv")
            self.assertNotIn("ds:org/priv", created)
            with self.assertRaises(fake_mods["huggingface_hub.errors"].GatedRepoError):
                lighton.ensure_private_dataset("org/gated")
            with self.assertRaises(fake_mods["huggingface_hub.errors"].GatedRepoError):
                paddle_sat.ensure_private_output("hf://datasets/org/gated/data")
            with self.assertRaises(fake_mods["huggingface_hub.errors"].GatedRepoError):
                granite.ensure_private_output("hf://datasets/org/gated/data")
            with self.assertRaises(fake_mods["huggingface_hub.errors"].GatedRepoError):
                hpd.ensure_private_dataset("org/gated")
            self.assertNotIn("ds:org/gated", created)
            with self.assertRaises(SystemExit):
                ovis.ensure_private_dataset("org/pub")
            with self.assertRaises(SystemExit):
                xiaomi.ensure_private_dataset("org/pub")
            with self.assertRaises(SystemExit):
                granite.ensure_private_output("hf://datasets/org/pub/data")
            with self.assertRaises(SystemExit):
                hpd.ensure_private_dataset("org/pub")
            with self.assertRaises(SystemExit):
                hpd.ensure_private_dataset("not-a-repo")
            with self.assertRaises(SystemExit):
                paddle_sat.ensure_private_output("/tmp/local-paddle")
            with self.assertRaises(SystemExit):
                granite.ensure_private_output("/tmp/local-granite")

            cohere.ensure_private_output("hf://buckets/org/fresh-bucket/out", False)
            self.assertIn("b:org/fresh-bucket", created)
            with self.assertRaises(SystemExit):
                cohere.ensure_private_output("/tmp/local-dir", False)

            qwen.ensure_private_output("hf://datasets/org/fresh-qwen/data")
            self.assertIn("ds:org/fresh-qwen", created)
            with self.assertRaises(SystemExit):
                qwen.ensure_private_output("org/bare-is-local")

            # Post-creation race: missing at initial check, then concurrent public creation makes
            # create_repo(exist_ok=True) a no-op -> re-fetch MUST fail closed!
            with self.assertRaises(SystemExit):
                lighton.ensure_private_dataset("org/raced-public")

    def test_glm_push_dataset_card_preserves_configs_and_dataset_info_on_pr_revision(self) -> None:
        pushed_calls: list[dict[str, Any]] = []

        class FakeCard:
            def __init__(self, content: str) -> None:
                self.content = content
                self.data: dict[str, Any] = {"tags": ["glm-ocr"]}

            @classmethod
            def load(cls, path: str) -> FakeCard:
                c = cls("pushed")
                c.data = {
                    "configs": [{"config_name": "glm", "data_files": [{"split": "train", "path": "glm/train-*"}]}],
                    "dataset_info": {"features": [{"name": "markdown", "dtype": "string"}]},
                }
                return c

            def push_to_hub(self, repo_id: str, *, token: str | None = None, revision: str | None = None, create_pr: bool = False) -> None:
                pushed_calls.append(
                    {"repo_id": repo_id, "revision": revision, "create_pr": create_pr, "data": dict(self.data)}
                )

        dl_revisions: list[str | None] = []

        def fake_download(repo_id: str, filename: str, *, repo_type: str, revision: str | None = None, token: str | None = None) -> str:
            dl_revisions.append(revision)
            return "/tmp/fake-readme.md"

        fake_hub = types.ModuleType("huggingface_hub")
        setattr(fake_hub, "DatasetCard", FakeCard)
        setattr(fake_hub, "hf_hub_download", fake_download)
        setattr(fake_hub, "login", lambda *a, **kw: None)
        fake_datasets = types.ModuleType("datasets")
        setattr(fake_datasets, "load_dataset", lambda *a, **kw: None)
        fake_pil = types.ModuleType("PIL")
        fake_pil_img = types.ModuleType("PIL.Image")
        setattr(fake_pil_img, "Image", object)
        setattr(fake_pil, "Image", fake_pil_img)
        fake_toolz = types.ModuleType("toolz")
        setattr(fake_toolz, "partition_all", lambda *a: [])
        fake_vllm = types.ModuleType("vllm")
        setattr(fake_vllm, "LLM", object)
        setattr(fake_vllm, "SamplingParams", object)
        stub_mods = {
            "torch": types.ModuleType("torch"),
            "datasets": fake_datasets,
            "huggingface_hub": fake_hub,
            "PIL": fake_pil,
            "PIL.Image": fake_pil_img,
            "toolz": fake_toolz,
            "toolz.itertoolz": types.SimpleNamespace(partition_all=lambda *a: []),
            "vllm": fake_vllm,
        }
        commit_info = types.SimpleNamespace(pr_revision="refs/pr/42")

        with mock.patch.dict(sys.modules, stub_mods):
            glm = _load_script("ocr/glm-ocr.py", "glm_ocr_card_test")
            glm.push_dataset_card(
                "org/bench",
                "---\ntags:\n- glm-ocr\n---\n# Card",
                token="t",
                commit_info=commit_info,
                create_pr=True,
            )

        self.assertEqual(dl_revisions, ["refs/pr/42"])
        self.assertEqual(len(pushed_calls), 1)
        self.assertEqual(pushed_calls[0]["revision"], "refs/pr/42")
        self.assertFalse(pushed_calls[0]["create_pr"])
        self.assertIn("configs", pushed_calls[0]["data"])
        self.assertIn("dataset_info", pushed_calls[0]["data"])

    def test_compile_cache_runtime_fail_open_and_engine_error_propagation(self) -> None:
        """Runtime test of enter_compile_cache + AST check across all 4 vLLM scripts."""
        import ast
        import contextlib

        lighton = _load_script("ocr/lighton-ocr3-saturate.py", "lighton_cc_runtime_test")

        # 1. Cache entry failure fails open, and an error in the Engine/body still propagates
        class ExplodingCache:
            def __enter__(self) -> ExplodingCache:
                raise RuntimeError("cache bucket offline")

            def __exit__(self, *args: object) -> bool:
                return False

        fake_cc = types.ModuleType("saturate.labs.compile_cache")
        setattr(fake_cc, "default_key", lambda *a, **kw: "vllm/model/key")
        setattr(fake_cc, "compile_cache", lambda *a, **kw: ExplodingCache())
        fake_labs = types.ModuleType("saturate.labs")
        fake_sat = types.ModuleType("saturate")
        with mock.patch.dict(
            sys.modules,
            {"saturate": fake_sat, "saturate.labs": fake_labs, "saturate.labs.compile_cache": fake_cc},
        ):
            with self.assertRaisesRegex(RuntimeError, "engine boom"):
                with contextlib.ExitStack() as stack:
                    lighton.enter_compile_cache(stack, "hf://buckets/org/cc", "m", "img:1")
                    raise RuntimeError("engine boom")

        # 2. Successful cache restore passes save=False and still lets body errors propagate cleanly
        recorded: dict[str, Any] = {}

        class GoodCache:
            def __init__(self, location: Any, *, engine: str, key: str, save: bool) -> None:
                recorded.update({"location": location, "engine": engine, "key": key, "save": save, "exited": False})
                self.report = types.SimpleNamespace(restore="restored", archive="hf://buckets/org/cc/k.tar")

            def __enter__(self) -> GoodCache:
                return self

            def __exit__(self, *args: object) -> bool:
                recorded["exited"] = True
                return False

        setattr(fake_cc, "compile_cache", GoodCache)
        with mock.patch.dict(
            sys.modules,
            {"saturate": fake_sat, "saturate.labs": fake_labs, "saturate.labs.compile_cache": fake_cc},
        ):
            with self.assertRaisesRegex(RuntimeError, "pump boom"):
                with contextlib.ExitStack() as stack:
                    lighton.enter_compile_cache(stack, "hf://buckets/org/cc", "m", "img:1")
                    raise RuntimeError("pump boom")
        self.assertIs(recorded["save"], False)
        self.assertTrue(recorded["exited"])

        # 3. Structural check across all vLLM hero scripts: save=False, Engine/pump outside cache try
        vllm_scripts = (
            "ocr/lighton-ocr3-saturate.py",
            "ocr/ovis-ocr2-saturate.py",
            "ocr/xiaomi-ocr-0-saturate.py",
            "ocr/paddleocr-vl-1.8-saturate.py",
            "transcription/cohere-transcribe-2-saturate.py",
            "embeddings/generate-embeddings-saturate.py",
            "video/qwen38-caption.py",
        )
        for rel in vllm_scripts:
            with self.subTest(script=rel):
                src = (ROOT / rel).read_text(encoding="utf-8")
                tree = ast.parse(src, filename=rel)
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
                inner_names = {
                    n.func.id
                    for n in ast.walk(ast.Module(body=try_node.body, type_ignores=[]))
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                }
                self.assertNotIn("Engine", inner_names, f"{rel} wraps Engine inside fail-open compile_cache try!")
                self.assertNotIn("pump", inner_names, f"{rel} wraps pump inside fail-open compile_cache try!")

    def test_paddle_saturate_helpers_shard_card_and_image_decoder(self) -> None:
        paddle_sat = _load_script("ocr/paddleocr-vl-1.8-saturate.py", "paddle_sat_helpers_test")
        self.assertEqual(paddle_sat.parse_shard("0/4"), (0, 4))
        self.assertEqual(paddle_sat.parse_shard("3/4"), (3, 4))
        with self.assertRaises(Exception):
            paddle_sat.parse_shard("4/4")
        self.assertEqual(paddle_sat.prompt_for_label("table"), "Table Recognition:")
        self.assertEqual(paddle_sat.prompt_for_label("display_formula"), "Formula Recognition:")
        self.assertEqual(paddle_sat.prompt_for_label("paragraph_title"), "OCR:")
        self.assertEqual(paddle_sat.hub_target("hf://buckets/org/bkt/sub"), ("bucket", "org/bkt"))
        self.assertEqual(paddle_sat.hub_target("hf://datasets/org/ds/data"), ("dataset", "org/ds"))
        self.assertIsNone(paddle_sat.hub_target("/tmp/local"))

        # Card redacts HF tokens, replaces only output positional, and omits stray `--` after URL
        ns = types.SimpleNamespace(input="org/in", output="org/out")
        md = paddle_sat.build_card_markdown(ns, argv=["org/in", "org/out", "--private", "hf_abcdefghijklmnopqrstuvwxyz"])
        self.assertIn("## Reproduction", md)
        self.assertIn("<output>", md)
        self.assertIn("hf_***", md)
        self.assertNotIn("hf_abcdefghijklmnopqrstuvwxyz", md)
        self.assertNotIn("paddleocr-vl-1.8-saturate.py -- ", md)

    def test_paddle_saturate_corrupt_image_stem_shard_and_unresolved_prior_errors(self) -> None:
        paddle_sat = _load_script("ocr/paddleocr-vl-1.8-saturate.py", "paddle_sat_p1_test")

        # 1. Undecoded Hub dataset yields valid / corrupt / valid bytes cleanly without aborting iteration,
        #    and unresolved prior errors in the shard are counted accurately.
        class FakeDsImage:
            def __init__(self, decode: bool = True) -> None:
                self.decode = decode

        class FakeStream:
            def __init__(self, rows: list[dict[str, Any]]) -> None:
                self._rows = rows
                self.features = {"image": FakeDsImage(decode=True)}
                self.info = types.SimpleNamespace(config_name="default")
                self.cast_called_decode_false = False

            def cast_column(self, col: str, feat: FakeDsImage) -> FakeStream:
                if col == "image" and feat.decode is False:
                    self.cast_called_decode_false = True
                return self

            def __iter__(self):
                return iter(self._rows)

        stream = FakeStream([
            {"id": "p0", "image": {"bytes": b"VALID_0"}},
            {"id": "p1", "image": {"bytes": b"CORRUPT_BYTES"}},
            {"id": "p2", "image": {"bytes": b"VALID_2"}},
            {"id": "p3", "image": {"bytes": b"PRIOR_ERR"}},
        ])
        fake_datasets = types.ModuleType("datasets")
        setattr(fake_datasets, "Image", FakeDsImage)
        setattr(fake_datasets, "load_dataset", lambda *a, **kw: stream)
        fake_sat = types.ModuleType("saturate")
        setattr(fake_sat, "shard_of", lambda rid, world: 0)
        setattr(fake_sat, "bucket_rows", lambda *a, **kw: iter(()))

        ns = types.SimpleNamespace(
            input="org/scans", config=None, split="train", image_column="image",
            id_column="id", limit=None, stem_ids=False,
        )
        unresolved = [0]
        skipped = [0]
        with mock.patch.dict(sys.modules, {"datasets": fake_datasets, "saturate": fake_sat}):
            got = list(paddle_sat.iter_input_pages(ns, 0, 1, {"p3", "unrelated_other_shard"}, {"p3"}, unresolved, skipped))
        self.assertTrue(stream.cast_called_decode_false)
        self.assertEqual([pid for pid, _ in got], ["p0", "p1", "p2"])
        self.assertEqual(unresolved[0], 1)
        self.assertEqual(skipped[0], 1)  # shard-local skip count excludes unrelated_other_shard!

        # 2. `--stem-ids` validates stem uniqueness BEFORE applying resume `skip_ids` so a rerun
        #    cannot silently skip a stem collision (`a/page01.jpg`, `b/page01.png`), even when
        #    `page01` is already in `skip_ids`!
        seen_ids_fn: list[Any] = []

        def fake_bucket_rows(pattern: str, *, ids: Any = "path", skip: Any = None, limit: Any = None, read: bool = True, shard: Any = None):
            seen_ids_fn.append((ids, read, skip))
            paths = ["buckets/org/b/a/page01.jpg", "buckets/org/b/b/page01.png"]
            for p in paths:
                rid = ids(p) if callable(ids) else p
                if skip and rid in skip:
                    continue
                yield rid, {"path": p, "bytes": b"x"}

        setattr(fake_sat, "bucket_rows", fake_bucket_rows)
        ns_bkt = types.SimpleNamespace(
            input="hf://buckets/org/b/**/*.jpg", config=None, split="train", image_column="image",
            id_column=None, limit=None, stem_ids=True,
        )
        with mock.patch.dict(sys.modules, {"saturate": fake_sat}):
            with self.assertRaises(SystemExit):
                list(paddle_sat.iter_input_pages(ns_bkt, 0, 4, {"page01"}, set(), [0]))
        self.assertTrue(callable(seen_ids_fn[0][0]))
        self.assertIs(seen_ids_fn[0][1], False)  # pre-pass ran with read=False before skip!
        self.assertEqual(seen_ids_fn[0][0]("buckets/org/b/a/page01.jpg"), "page01")
        self.assertEqual(seen_ids_fn[0][0]("buckets/org/b/b/page01.png"), "page01")

        # 3. Path-backed remote Hub image (`{"bytes": None, "path": "hf://..."}`) uses datasets.Image.decode_example
        decoded_calls: list[dict[str, Any]] = []

        class FakePILImg:
            mode = "RGB"
            size = (10, 10)
            info: dict[str, Any] = {}

            def convert(self, m: str) -> FakePILImg:
                return self

        class FakeDecodeDsImage:
            def __init__(self, decode: bool = True) -> None:
                self.decode = decode

            def decode_example(self, val: dict[str, Any]) -> FakePILImg:
                decoded_calls.append(val)
                return FakePILImg()

        fake_pil = types.ModuleType("PIL")
        fake_pil_img_mod = types.ModuleType("PIL.Image")
        setattr(fake_pil_img_mod, "Image", FakePILImg)
        setattr(fake_pil_img_mod, "MAX_IMAGE_PIXELS", 100)
        fake_pil_ops = types.ModuleType("PIL.ImageOps")
        setattr(fake_pil_ops, "exif_transpose", lambda im: im)
        setattr(fake_pil, "Image", fake_pil_img_mod)
        setattr(fake_pil, "ImageOps", fake_pil_ops)
        fake_ds2 = types.ModuleType("datasets")
        setattr(fake_ds2, "Image", FakeDecodeDsImage)
        with mock.patch.dict(
            sys.modules,
            {"PIL": fake_pil, "PIL.Image": fake_pil_img_mod, "PIL.ImageOps": fake_pil_ops, "datasets": fake_ds2},
        ):
            res = paddle_sat.to_rgb_pil({"bytes": None, "path": "hf://datasets/org/ds/img.jpg"}, 2400)
        self.assertIsInstance(res, FakePILImg)
        self.assertEqual(len(decoded_calls), 1)

    def test_paddle_saturate_otsl_to_html_conversion(self) -> None:
        paddle_sat = _load_script("ocr/paddleocr-vl-1.8-saturate.py", "paddle_sat_otsl_test")

        # 1. Native OTSL with headers, colspan (<lcel>), rowspan (<ucel>), 2D span (<xcel>), and HTML escaping
        otsl = (
            "<ched>Depth &amp; <15><lcel><ched>B<nl>"
            "<fcel>1<fcel>2<ucel><nl>"
            "<fcel>Block<lcel><ecel><nl>"
            "<ucel><xcel><fcel>End<nl>"
        )
        out = paddle_sat.otsl_to_html(otsl)
        self.assertEqual(
            out,
            "<table><tbody>"
            '<tr><th colspan="2">Depth &amp;amp; &lt;15&gt;</th><th rowspan="2">B</th></tr>'
            "<tr><td>1</td><td>2</td></tr>"
            '<tr><td colspan="2" rowspan="2">Block</td><td></td></tr>'
            "<tr><td>End</td></tr>"
            "</tbody></table>",
        )

        # 2. Impossible boundary spans (lcel at col 0, ucel at row 0) sanitize cleanly to empty cells
        bad_bounds = "<lcel>bad<ucel>bad2<nl><xcel><fcel>ok<nl>"
        out_bad = paddle_sat.otsl_to_html(bad_bounds)
        self.assertNotIn("<lcel", out_bad)
        self.assertNotIn("<ucel", out_bad)
        self.assertIn("<td>ok</td>", out_bad)

        # 3. Existing leading HTML <table>/<tr> and non-cell prose pass through untouched
        html_tbl = "<table><tr><td>already</td></tr></table>"
        self.assertEqual(paddle_sat.postprocess_block_text("table", html_tbl), html_tbl)
        self.assertEqual(paddle_sat.postprocess_block_text("text", "<fcel>literal"), "<fcel>literal")
        # Bare <nl> without any OTSL cell token must NOT trigger conversion or drop prose
        self.assertEqual(paddle_sat.otsl_to_html("ordinary prose <nl> continued"), "ordinary prose <nl> continued")

        # 3b. Literal `<trace>` or `<tr>` inside an OTSL cell MUST convert & escape cleanly!
        tricky = "<fcel>A<trace> & B<fcel>C<tr>D<nl>"
        out_tricky = paddle_sat.otsl_to_html(tricky)
        self.assertEqual(
            out_tricky,
            "<table><tbody><tr><td>A&lt;trace&gt; &amp; B</td><td>C&lt;tr&gt;D</td></tr></tbody></table>",
        )

        # 3c. Partial rectangular 2D span (<ucel> without matching <xcel>) does not swallow neighbor cell
        partial_2d = "<fcel>Top<lcel><nl><ucel><fcel>Keep<nl>"
        out_p2d = paddle_sat.otsl_to_html(partial_2d)
        self.assertIn("<td>Keep</td>", out_p2d)
        self.assertIn('<td colspan="2">Top</td>', out_p2d)

        # 4. Runaway OTSL table is bounded by MAX_TABLE_ROWS / MAX_TABLE_COLS / MAX_TABLE_SPAN
        huge = "".join("<fcel>x" * 60 + "<nl>" for _ in range(150))
        out_huge = paddle_sat.otsl_to_html(huge)
        self.assertEqual(out_huge.count("<tr>"), paddle_sat.MAX_TABLE_ROWS)
        self.assertEqual(out_huge.split("</tr>", 1)[0].count("<td>"), paddle_sat.MAX_TABLE_COLS)

        wide_span = "<fcel>Wide" + "<lcel>" * 30 + "<nl>"
        out_wide = paddle_sat.otsl_to_html(wide_span)
        self.assertIn(f'colspan="{paddle_sat.MAX_TABLE_SPAN}"', out_wide)

        # 5. SERVING dict must be ast.literal_eval-able by external agents without importing the script
        src = (ROOT / "ocr/paddleocr-vl-1.8-saturate.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        serving_node = next(
            node.value
            for node in tree.body
            if isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "SERVING"
            and node.value is not None
        )
        parsed_serving = ast.literal_eval(serving_node)
        self.assertEqual(parsed_serving["model"], "PaddlePaddle/PaddleOCR-VL-1.8")
        # Crop pump disables fail_fast so per-crop errors reach page-level accounting
        self.assertIn("fail_fast=0", src)
        self.assertIn('TemporaryDirectory(prefix="pvl18-waves-")', src)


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
