"""Regression tests for tools/build-catalog.py (Run on Jobs Space generator)."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_module():
    spec = importlib.util.spec_from_file_location("build_catalog", ROOT / "tools" / "build-catalog.py")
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
    tools = [r for r in recipes if r["task"] == bc.DATA_TOOLS_TASK]
    assert len(tools) == len(bc.DATA_TOOL_RECIPES)
    for tool in tools:
        assert tool["declared"] is False
        assert tool["hub_model"] is False
        assert tool["command"]
        assert "your-token-here" not in tool["command"]
        assert "get_token()" not in tool["command"]


def test_agent_manifest_schema_and_generated_files():
    recipes = bc.load_recipes()
    out = bc.generate(recipes, {})
    assert set(out.keys()) == {"index.html", "README.md", "AGENTS.md", "llms.txt", "recipes.json"}
    assert "hf billing credits" in out["AGENTS.md"]
    assert "--scheduling-timeout" in out["AGENTS.md"]
    assert "recipes.json" in out["llms.txt"]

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
