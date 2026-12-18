"""Regression tests for tools/build-catalog.py (Run on Jobs Space generator).

Runnable directly (`python3 tests/test_build_catalog.py`) or with pytest.
"""

import importlib.util
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_module():
    spec = importlib.util.spec_from_file_location("build_catalog", ROOT / "tools" / "build-catalog.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bc = _load_module()


def test_commands_run_as_pasted_and_no_double_spaces():
    recipes = bc.load_recipes()
    assert bc.command_problems(recipes) == []
    for recipe in recipes:
        cmd = recipe["command"]
        if not cmd:
            continue
        for line in cmd.splitlines():
            body = line.lstrip(" ")
            assert "  " not in body, f"Double space in {recipe['script']}: {line!r}"


def test_easytranscriber_variants_have_distinct_model_flags():
    recipes = [r for r in bc.load_recipes() if r["script"] == "transcription/easytranscriber-transcribe.py"]
    by_model = {r["models"][0]: r for r in recipes}
    assert "CohereLabs/cohere-transcribe-03-2026" in by_model
    assert "distil-whisper/distil-large-v3.5" in by_model
    assert "facebook/mms-1b-all" not in by_model
    assert "--backend ct2 --transcription-model distil-whisper/distil-large-v3.5" in by_model["distil-whisper/distil-large-v3.5"]["command"]


def test_live_ocr_recipes_keep_expose_public():
    recipes = {r["script"]: r for r in bc.load_recipes() if r["script"].endswith("-live.py")}
    assert "ocr/lighton-ocr3-live.py" in recipes
    assert "ocr/unlimited-ocr2-live.py" in recipes
    for script, recipe in recipes.items():
        assert "--expose-public 7860" in recipe["command"], f"Missing --expose-public on {script}"


def test_superseded_embeddings_script_excluded():
    scripts = {r["script"] for r in bc.load_recipes()}
    assert "embeddings/generate-embeddings-vllm.py" not in scripts
    assert "embeddings/generate-embeddings-saturate.py" in scripts


def test_train_timm_output_names_match_model():
    recipes = [r for r in bc.load_recipes() if r["script"] == "classification/train-timm.py"]
    by_model = {r["models"][0]: r["command"] for r in recipes}
    assert "your-username/beans-vit-small" in by_model["timm/vit_small_patch16_224.augreg_in21k_ft_in1k"]
    assert "your-username/beans-vit-base" in by_model["timm/vit_base_patch16_224.augreg2_in21k_ft_in1k"]
    assert "your-username/beans-convnext-small" in by_model["timm/convnext_small.in12k_ft_in1k"]


def test_missing_core_ocr_and_bucket_variants_included():
    recipes = bc.load_recipes()
    scripts = {r["script"] for r in recipes}
    for expected in (
        "ocr/tesseract-ocr.py",
        "ocr/pp-ocrv6.py",
        "ocr/paddleocr-vl-1.8-saturate.py",
        "ocr/glm-ocr-bucket.py",
        "ocr/falcon-ocr-bucket.py",
        "ocr/surya-ocr-bucket.py",
    ):
        assert expected in scripts, f"Missing core OCR recipe {expected}"

    # Non-Hub engines must never leak into README declared models.
    declared = set(bc.declared_models(recipes))
    assert "Tesseract 5" not in declared
    assert "PaddlePaddle/PP-OCRv6" not in declared


def test_data_tools_promoted_and_not_declared():
    recipes = bc.load_recipes()
    tools = {r["script"]: r for r in recipes if r["task"] == bc.DATA_TOOLS_TASK}
    assert len(tools) == len(bc.DATA_TOOL_RECIPES)
    for tool in tools.values():
        assert tool["declared"] is False
        assert tool["hub_model"] is False
        assert tool["command"]
        assert "your-token-here" not in tool["command"]
        assert "get_token()" not in tool["command"]
    # atlas-export.py prepends username itself, so --space-name must not contain your-username/.
    assert "--space-name my-atlas" in tools["build-atlas/atlas-export.py"]["command"]
    assert tools["build-atlas/atlas-export.py"]["io"]["input_modality"] == "any"
    assert tools["build-atlas/atlas-export.py"]["io"]["image_column_flag"] == "--image-column"
    # 3-positional semantic-dedupe.py must record the output repo, not the column positional.
    assert tools["deduplication/semantic-dedupe.py"]["io"]["output_token"] == "your-username/dataset-deduped"
    assert "--max-samples 10" in tools["deduplication/semantic-dedupe.py"]["command"]


def test_io_and_flavor_fallbacks():
    by_script = {}
    for r in bc.load_recipes():
        by_script.setdefault(r["script"], []).append(r)

    # train-kev.py uses a single RW mount (:/mnt/kev), so local-dir (:ro) swap must be False.
    assert by_script["classification/train-kev.py"][0]["io"]["supports_local_dir"] is False
    # Documented recipes with --flavor in command must populate flavor.
    assert by_script["sam3/detect-objects.py"][0]["flavor"] == "a100-large"
    assert by_script["classification/train-setfit.py"][0]["flavor"] == "cpu-basic"
    assert by_script["gliner/extract-entities.py"][0]["flavor"] == "t4-small"
    # cohere-transcribe-2-saturate.py records glob suffix for bare-bucket rewriting.
    assert by_script["transcription/cohere-transcribe-2-saturate.py"][0]["io"]["input_glob_suffix"] == "/**/*.mp3"
    # generate-responses.py records column_default so text datasets still pass --prompt-column.
    assert by_script["vllm/generate-responses.py"][0]["io"]["column_flag"] == "--prompt-column"
    assert by_script["vllm/generate-responses.py"][0]["io"]["column_default"] is None
    assert by_script["embeddings/generate-embeddings.py"][0]["io"]["input_modality"] == "text"


def test_infer_io_skips_leading_double_dash_after_script_url():
    command = (
        "hf jobs uv run --flavor a10g-small --max-samples 10 \\\n"
        "    https://huggingface.co/datasets/uv-scripts/ocr/raw/main/demo.py \\\n"
        "    -- your-username/input your-username/output --max-samples 10"
    )
    arguments = [
        {"name": "input_dataset", "flags": [], "positional": True, "required": True, "type": "str", "default": None},
        {"name": "output_dataset", "flags": [], "positional": True, "required": True, "type": "str", "default": None},
    ]
    io = bc.infer_io("ocr", "run", "ocr/demo.py", command, arguments)
    assert io["input_kind"] == "dataset"
    assert io["input_token"] == "your-username/input"
    assert io["output_kind"] == "dataset"
    assert io["output_token"] == "your-username/output"


def test_verifications_are_model_aware_and_preserve_commit():
    recipes = bc.load_recipes()
    cohere = {r["models"][0]: r["verification"] for r in recipes if r["script"] == "transcription/cohere-transcribe-2.py"}
    assert cohere["CohereLabs/cohere-transcribe-2.0"]["job_url"].endswith("6b17ef8fa6a3f2fb2a451b5c")
    assert cohere["CohereLabs/cohere-transcribe-2.0-nano"]["job_url"].endswith("6b17ecd0a6a3f2fb2a44fd5d")
    assert cohere["CohereLabs/cohere-transcribe-2.0"]["commit"] == "03987c9"

    # Multi-model embedding runs link to their own job URLs; trailing periods on --model notes are stripped.
    ver = bc.load_verifications()
    assert ("embeddings/generate-embeddings.py", "nomic-ai/nomic-embed-text-v1.5") in ver
    assert ("embeddings/generate-embeddings.py", "nomic-ai/nomic-embed-text-v1.5.") not in ver
    emb = {r["models"][0]: r["verification"] for r in recipes if r["script"] == "embeddings/generate-embeddings.py"}
    assert emb["BAAI/bge-m3"]["job_url"].endswith("6af33f709737d9a9e090e7bc")
    assert emb["sentence-transformers/all-MiniLM-L6-v2"]["job_url"].endswith("6af342969737d9a9e090ef50")
    assert emb["BAAI/bge-m3"]["outcome"] == "pass"

    # Non-default train-timm backbones without their own verification entry do not inherit convnext_tiny's job URL.
    timm = {r["models"][0]: r["verification"] for r in recipes if r["script"] == "classification/train-timm.py"}
    assert timm["timm/convnext_tiny.in12k_ft_in1k"] is not None
    assert timm["timm/vit_small_patch16_224.augreg_in21k_ft_in1k"] is None


def test_deep_links_are_url_encoded():
    recipes = bc.load_recipes()
    out = bc.generate(recipes, {})
    for href in re.findall(r'href="([^"]+\?model=[^"]+)"', out["index.html"]):
        assert " " not in href, f"Unencoded space in deep link: {href}"
        assert "→" not in href, f"Unencoded arrow in deep link: {href}"
        assert "(" not in href, f"Unencoded paren in deep link: {href}"


def test_agent_manifest_schema_and_generated_files():
    recipes = bc.load_recipes()
    out = bc.generate(recipes, {})
    assert set(out.keys()) == {"index.html", "README.md", "AGENTS.md", "llms.txt", "sitemap.xml", "recipes.json"}
    assert "hf billing credits" in out["AGENTS.md"]
    assert "--scheduling-timeout" in out["AGENTS.md"]
    assert "recipes.json" in out["llms.txt"]
    assert bc.STATIC_SPACE_URL in out["llms.txt"]
    assert "sitemap.xml" in out["llms.txt"]

    manifest = json.loads(out["recipes.json"])
    assert manifest["schema_version"] == 2
    assert len(manifest["data_tools"]) == len(bc.DATA_TOOLS)

    with_args = [r for r in manifest["recipes"] if r.get("args")]
    assert len(with_args) >= len(manifest["recipes"]) - 2
    with_ver = [r for r in manifest["recipes"] if r.get("verification")]
    assert len(with_ver) > 0
    fast_imgs = [r for r in manifest["recipes"] if r.get("fast_image")]
    assert any(r["script"] == "ocr/pp-ocrv6.py" for r in fast_imgs)
    assert any(r["script"] == "ocr/paddleocr-vl-1.8.py" for r in fast_imgs)


def test_discoverability_and_verified_filter():
    recipes = bc.load_recipes()
    out = bc.generate(recipes, {})

    # README frontmatter declares tags, datasets, models, and direct static URLs.
    readme = out["README.md"]
    assert "\ntags:\n  - hf-jobs\n" in readme
    assert "\ndatasets:\n" in readme
    assert "  - uv-scripts/ocr\n" in readme
    assert "  - uv-scripts/ocr-demo\n" in readme
    assert f"{bc.STATIC_SPACE_URL}/llms.txt" in readme
    assert f"{bc.STATIC_SPACE_URL}/recipes.json" in readme

    # index.html has canonical/describedby/JSON-LD, verified filter matching data-verified rows, ⌘K badge, and footer link.
    page = out["index.html"]
    assert f'<link rel="canonical" href="{bc.STATIC_SPACE_URL}/">' in page
    assert '<link rel="describedby" type="text/markdown" href="llms.txt">' in page
    assert 'id="q-kbd"' in page
    assert "postMessage({ hash }, 'https://huggingface.co')" in page
    assert "addEventListener('hashchange'" in page
    assert "!e.shiftKey" in page
    assert "issues/new?title=Recipe+request" in page
    assert 'href="sitemap.xml"' in page

    ld_match = re.search(r'<script type="application/ld\+json">(.*?)</script>', page, re.S)
    assert ld_match, "Missing JSON-LD script in index.html"
    ld = json.loads(ld_match.group(1))
    assert ld["@type"] == "WebSite"
    assert ld["mainEntity"]["@type"] == "ItemList"
    assert ld["mainEntity"]["numberOfItems"] == len(ld["mainEntity"]["itemListElement"]) >= 60

    verified_rows = len(re.findall(r'data-verified="1"', page))
    chip_match = re.search(r'id="filter-verified"[^>]*>✓ Verified <span class="count">(\d+)</span>', page)
    assert chip_match, "Missing verified filter chip"
    assert int(chip_match.group(1)) == verified_rows > 0

    # sitemap.xml is valid XML listing only canonical static resources (no query-param duplicates).
    root = ET.fromstring(out["sitemap.xml"])
    ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    locs = [el.text for el in root.findall("s:url/s:loc", ns)]
    assert locs == [
        f"{bc.STATIC_SPACE_URL}/",
        f"{bc.STATIC_SPACE_URL}/llms.txt",
        f"{bc.STATIC_SPACE_URL}/AGENTS.md",
        f"{bc.STATIC_SPACE_URL}/recipes.json",
    ]


if __name__ == "__main__":
    tests = [name for name in sorted(globals()) if name.startswith("test_")]
    for name in tests:
        globals()[name]()
        print(f"PASS {name}")
    print(f"All {len(tests)} tests passed.")
    sys.exit(0)
