#!/usr/bin/env python3
"""Generate the Run on Jobs Space from the recipes in this repo.

    python3 tools/build-catalog.py                   # write run-on-jobs/
    python3 tools/build-catalog.py --verify-models   # also check each declared model on the Hub

The sync workflow runs this on merge, so run-on-jobs/ is not committed.

Scripts are only parsed, never imported or run. Standard library only.

Within each task, models are listed newest first, by the date the model was created on the Hub. Without
network access the dates are missing, and the models are listed alphabetically.
"""

import argparse
import ast
import concurrent.futures
import html
import json
import re
import shutil
import sys
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "run-on-jobs"
HUB_BASE = "https://huggingface.co/datasets/uv-scripts"
SPACE_URL = "https://huggingface.co/spaces/uv-scripts/run-on-jobs"
STATIC_SPACE_URL = "https://uv-scripts-run-on-jobs.static.hf.space"
SPACE_TAGS = [
    "hf-jobs",
    "uv-scripts",
    "ocr",
    "transcription",
    "embeddings",
    "fine-tuning",
    "batch-inference",
]

TASKS = {
    "ocr": "OCR",
    "transcription": "Transcription",
    "sam3": "Segmentation",
    "vlm-object-detection": "Object detection",
    "video": "Video",
    "classification": "Classification",
    "gliner": "Entities",
    "embeddings": "Embeddings",
    "vllm": "Bulk inference",
}
TRAINING_TASK = "Fine-tuning"
DATA_TOOLS_TASK = "Data tools"
TASK_ORDER = [*TASKS.values(), TRAINING_TASK, DATA_TOOLS_TASK]

DATA_TOOLS = {
    "object-detection": "Check and convert detection datasets",
    "deduplication": "Remove near-duplicate text",
    "build-atlas": "Build an embedding atlas",
    "iiif-tiles": "Publish images as a IIIF collection",
    "data-processing": "Convert uploads to optimized Parquet",
}

# Curated runnable entries for the Data tools tab (scripts without a single Hub model).
# Each still reads its AST arguments and summary directly from the repo file.
DATA_TOOL_RECIPES = [
    {
        "name": "Semantic deduplication (SemHash)",
        "script": "deduplication/semantic-dedupe.py",
        "flavor": "cpu-xl",
        "command": (
            "hf jobs uv run --flavor cpu-xl -s HF_TOKEN \\\n"
            f"    {HUB_BASE}/deduplication/raw/main/semantic-dedupe.py \\\n"
            "    INPUT_DATASET text your-username/dataset-deduped"
        ),
        "input_modality": "text",
    },
    {
        "name": "Embedding Atlas (static Space)",
        "script": "build-atlas/atlas-export.py",
        "flavor": "t4-small",
        "command": (
            "hf jobs uv run --flavor t4-small -s HF_TOKEN \\\n"
            f"    {HUB_BASE}/build-atlas/raw/main/atlas-export.py \\\n"
            "    INPUT_DATASET --space-name my-atlas"
        ),
        "input_modality": "any",
    },
    {
        "name": "IIIF static image collection",
        "script": "iiif-tiles/iiif.py",
        "flavor": "cpu-upgrade",
        "command": (
            "hf jobs uv run --flavor cpu-upgrade -s HF_TOKEN \\\n"
            f"    {HUB_BASE}/iiif-tiles/raw/main/iiif.py \\\n"
            "    publish hf://buckets/your-username/source-images hf://buckets/your-username/my-collection"
        ),
        "input_modality": "image",
    },
    {
        "name": "Bucket webhook → optimized Parquet",
        "script": "data-processing/optimize-parquet.py",
        "flavor": "cpu-upgrade",
        "command": (
            "hf jobs run --flavor cpu-upgrade --timeout 2h -e OUTPUT_BUCKET=your-username/parquet-out \\\n"
            "    ghcr.io/astral-sh/uv:python3.12-bookworm \\\n"
            f"    uv run {HUB_BASE}/data-processing/raw/main/optimize-parquet.py"
        ),
        "input_modality": "any",
    },
    {
        "name": "Object detection dataset validator",
        "script": "object-detection/validate-hf-dataset.py",
        "flavor": "cpu-basic",
        "command": (
            "hf jobs uv run --flavor cpu-basic \\\n"
            f"    {HUB_BASE}/object-detection/raw/main/validate-hf-dataset.py \\\n"
            "    merve/test-coco-dataset --max-samples 100"
        ),
        "input_modality": "image",
    },
]

# Recipes without a [tool.hf-jobs] header whose documented command passed a smoke Job with checked output.
# Only these and header recipes are declared on model pages.
SMOKE_TESTED_EXAMPLES = {
    "gliner/extract-entities.py",
    "sam3/detect-objects.py",
    "sam3/segment-objects.py",
}

# Models other than a script's default that ran the recipe in a smoke Job with checked output.
# Each gets its own entry on the page and on its model page, with `--model <id>` in the command.
TESTED_MODELS = {
    "embeddings/generate-embeddings.py": [
        "BAAI/bge-small-en-v1.5",
        "BAAI/bge-base-en-v1.5",
        "BAAI/bge-m3",
        "sentence-transformers/all-mpnet-base-v2",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "intfloat/multilingual-e5-small",
        "intfloat/multilingual-e5-large",
        "Qwen/Qwen3-Embedding-0.6B",
        "google/embeddinggemma-2",
    ],
    # Backbones that do well with the default command (lr 5e-5). CNNs such as resnet50.a1_in1k ran
    # but stayed at 47-63% top-1 on beans in 3 epochs with it, so they are not listed.
    "classification/train-timm.py": [
        "timm/vit_small_patch16_224.augreg_in21k_ft_in1k",
        "timm/vit_base_patch16_224.augreg2_in21k_ft_in1k",
        "timm/convnext_small.in12k_ft_in1k",
    ],
    "transcription/cohere-transcribe-2.py": [
        "CohereLabs/cohere-transcribe-2.0-nano",
    ],
    "transcription/cohere-transcribe-2-saturate.py": [
        "CohereLabs/cohere-transcribe-2.0-nano-vllm",
    ],
}

# Extra model variants whose CLI flags differ from a plain `--model <id>` override.
MODEL_VARIANTS = {
    "transcription/easytranscriber-transcribe.py": [
        (
            "distil-whisper/distil-large-v3.5",
            "--backend ct2 --transcription-model distil-whisper/distil-large-v3.5",
        ),
    ],
}

# Left out of the Space until they run again, or superseded by a newer recipe for the same model.
BROKEN = set()
SUPERSEDED = {
    "embeddings/generate-embeddings-vllm.py",
}

# Listed on the page, but not declared on model pages until the plain command works for the model.
NOT_DECLARED = {
    "vllm/generate-responses.py",  # the default model needs --max-model-len on the header's a100-large
}

# Recipe metadata that names a family or local engine rather than a Hub repo.
# Listed in the catalog UI, excluded from README.md `models:` and `--verify-models`.
NOT_HUB_MODELS = {"PaddlePaddle/PP-OCRv6", "Tesseract 5"}

EXTERNAL_MODEL_LINKS = {
    "Tesseract 5": ("Tesseract on GitHub", "https://github.com/tesseract-ocr/tesseract"),
    "PaddlePaddle/PP-OCRv6": ("PP-OCRv6 blog post", "https://huggingface.co/blog/PaddlePaddle/pp-ocrv6"),
}

# Quiet 1-line quick picks shown at the top of crowded tasks.
QUICK_PICKS = {
    "OCR": [
        ("Fast & cheap", "lightonai/LightOnOCR-3-0.8B"),
        ("Tables & layout", "PaddlePaddle/PaddleOCR-VL-1.8"),
        ("Structured JSON", "numind/NuExtract3"),
        ("Classical GPU (T4)", "PaddlePaddle/PP-OCRv6"),
        ("CPU baseline", "Tesseract 5"),
    ],
    "Transcription": [
        ("Fastest batch (vLLM)", "CohereLabs/cohere-transcribe-2.0-vllm"),
        ("Speaker diarization", "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"),
        ("Timestamps (transformers)", "CohereLabs/cohere-transcribe-2.0"),
        ("Fast English CTC", "ibm-granite/granite-speech-5.0-470m-turboctc"),
    ],
    "Embeddings": [
        ("High-throughput vLLM", "Qwen/Qwen3-Embedding-0.6B"),
        ("Fast multilingual", "BAAI/bge-m3"),
        ("Lightweight default", "sentence-transformers/all-MiniLM-L6-v2"),
        ("Newest", "google/embeddinggemma-2"),
    ],
}

# Added to a command when the script has --max-samples and its documented example does not set one.
FIRST_RUN_SAMPLES = 10

OCR_SUPPORT_LEVELS = {"core", "experimental"}
SKIP_SCRIPT = re.compile(r"(^_|^test_|conftest|setup|benchmark|judge|compare)", re.IGNORECASE)
ALTERNATIVE_SCRIPT = re.compile(r"saturate|live|server|fleet|fewshot|bucket", re.IGNORECASE)
PATH_ARGUMENT = re.compile(r"^(input|output)$|_dir$|_path$|_folder$")
MODEL_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.+-]+$")
PLACEHOLDER_OWNERS = {
    "org", "datasets", "models", "hf", "bucket", "buckets",
    "input", "output", "user", "your", "username", "path", "dir", "my-org", "uv-scripts",
}
NON_PRIMARY_MODEL_CONSTANTS = ("EMISSIONS", "FALLBACK", "WHISPER_DEFAULT")

STATUS = {"header": "command ready", "documented": "example command", "flags-needed": "read the script first"}
ROW_STATUS = {"header": "command ready", "documented": "example command", "flags-needed": "no command yet"}

TASK_DEFAULT_MODALITY = {
    "OCR": "image",
    "Transcription": "audio",
    "Segmentation": "image",
    "Object detection": "image",
    "Video": "video",
    "Classification": "text",
    "Entities": "text",
    "Embeddings": "text",
    "Bulk inference": "text",
    "Fine-tuning": "text",
    "Data tools": "any",
}

PERMISSIVE_LICENSES = {
    "apache-2.0", "mit", "bsd-3-clause", "bsd-2-clause", "cc-by-4.0", "cc0-1.0", "isc", "mpl-2.0",
}


def read_header(text):
    match = re.search(r"(?m)^# /// script\n((?:#.*\n)*?)# ///", text)
    if not match:
        return {}
    lines = [line[2:] if line.startswith("# ") else line[1:] for line in match.group(1).splitlines()]
    try:
        return tomllib.loads("\n".join(lines)).get("tool", {}).get("hf-jobs", {})
    except tomllib.TOMLDecodeError:
        return {}


def _const_value(node, constants):
    """Evaluate a simple AST literal, constant reference, or list/tuple of literals."""
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        if isinstance(node.operand.value, (int, float)):
            return -node.operand.value
    if isinstance(node, (ast.List, ast.Tuple)):
        items = [_const_value(elt, constants) for elt in node.elts]
        if all(item is not None for item in items):
            return items
    return None


def _help_text(node, constants):
    """Extract a readable help string from an AST node (constant, simple f-string, or concat)."""
    if node is None:
        return None
    if isinstance(node, ast.Attribute) and node.attr == "SUPPRESS":
        return "SUPPRESS"
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return " ".join(node.value.split())
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
            elif isinstance(value, ast.FormattedValue):
                resolved = _const_value(value.value, constants)
                if resolved is not None:
                    parts.append(str(resolved))
                elif isinstance(value.value, ast.Name):
                    parts.append(value.value.id)
        text = " ".join("".join(parts).split())
        return text or None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _help_text(node.left, constants) or ""
        right = _help_text(node.right, constants) or ""
        text = " ".join((left + right).split())
        return text or None
    return None


def _arg_type(keywords):
    action_node = keywords.get("action")
    action = action_node.value if isinstance(action_node, ast.Constant) else None
    if action in ("store_true", "store_false", "BooleanOptionalAction"):
        return "bool", action
    if isinstance(action_node, ast.Attribute) and action_node.attr == "BooleanOptionalAction":
        return "bool", "BooleanOptionalAction"
    type_node = keywords.get("type")
    if isinstance(type_node, ast.Name) and type_node.id in ("int", "float", "str", "bool"):
        return type_node.id, action
    return "str", action


def read_arguments(tree):
    """Return module constants and structured add_argument specs, using only the syntax tree."""
    constants = {}
    for node in tree.body:
        is_single_assign = isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
        if is_single_assign:
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, (str, int, float, bool)):
                constants[node.targets[0].id] = node.value.value
            elif isinstance(node.value, (ast.List, ast.Tuple)):
                elts = [e.value for e in node.value.elts if isinstance(e, ast.Constant)]
                if len(elts) == len(node.value.elts):
                    constants[node.targets[0].id] = elts

    arguments = []
    seen = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"):
            continue
        names = [arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
        if not names:
            continue
        keywords = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
        help_str = _help_text(keywords.get("help"), constants)
        if help_str == "SUPPRESS":
            continue
        arg_type, action = _arg_type(keywords)
        default = _const_value(keywords.get("default"), constants)
        if default is None and action == "store_true":
            default = False
        elif default is None and action == "store_false":
            default = True
        positional = not names[0].startswith("-")
        long_flags = [n for n in names if n.startswith("--")]
        primary = long_flags[0] if long_flags else names[0]
        if primary in seen:
            continue
        seen.add(primary)
        req_node = keywords.get("required")
        required = positional or (isinstance(req_node, ast.Constant) and req_node.value is True)
        nargs_node = keywords.get("nargs")
        if positional and isinstance(nargs_node, ast.Constant) and nargs_node.value in ("?", "*"):
            required = False
        choices = _const_value(keywords.get("choices"), constants)
        entry = {
            "name": primary,
            "flags": names,
            "positional": positional,
            "required": required,
            "type": arg_type,
            "default": default,
        }
        if isinstance(choices, list) and choices:
            entry["choices"] = choices
        if help_str:
            entry["help"] = help_str[:220]
        arguments.append(entry)
    return constants, arguments


def find_models(constants, arguments):
    candidates = []
    for argument in arguments:
        if isinstance(argument["default"], str) and "model" in argument["name"].lower() and MODEL_ID.match(argument["default"]):
            candidates.append(argument["default"])
    for name, value in constants.items():
        if not isinstance(value, str):
            continue
        upper = name.upper()
        if any(skip in upper for skip in NON_PRIMARY_MODEL_CONSTANTS):
            continue
        if "MODEL" in upper and MODEL_ID.match(value):
            candidates.append(value)
    unique = dict.fromkeys(candidates)
    return [model for model in unique if model.split("/")[0].lower() not in PLACEHOLDER_OWNERS]


def lines_without_examples(tree):
    """Return the line numbers where an `hf jobs uv run` is not a documented example.

    An f-string is a template the script fills in when it runs, such as the card it writes for its output.
    A one-line string holds only part of a command, such as one line of a printed example.
    """
    skipped = set()
    for node in ast.walk(tree):
        is_f_string = isinstance(node, ast.JoinedStr)
        is_one_line_string = isinstance(node, ast.Constant) and isinstance(node.value, str) and node.lineno == node.end_lineno
        if (is_f_string or is_one_line_string) and node.end_lineno is not None:
            skipped.update(range(node.lineno, node.end_lineno + 1))
    return skipped


def first_documented_command(text, tree, script_name, url):
    """Return the first documented example that launches this script, as (job_flags, script_arguments)."""
    skipped_lines = lines_without_examples(tree)
    for match in re.finditer(r"hf jobs uv run(?:[^\n]*\\\n)*[^\n]*", text):
        if script_name not in match.group(0):
            continue
        if text.count("\n", 0, match.start()) + 1 in skipped_lines:
            continue
        lines = [re.sub(r"^\s*(#\s*)?", "", line).rstrip(" \\") for line in match.group(0).split("\n")]
        command = " \\\n    ".join(line for line in lines if line)
        if url not in command:
            command = re.sub(r"(?<![\w/.-])" + re.escape(script_name), url, command)
        if url not in command:
            continue
        job_flags, script_arguments = command.split(url, 1)
        return job_flags, script_arguments
    return None


def format_command(job_flags, url, script_arguments):
    command = job_flags.replace("-s HF_TOKEN=HF_TOKEN", "-s HF_TOKEN").rstrip(" \\\n") + f" \\\n    {url}"
    script_arguments = script_arguments.strip(" \\\n")
    if script_arguments:
        command += f" \\\n    {script_arguments}"
    return normalize_placeholders(command)


def normalize_placeholders(command):
    """Rewrite stand-ins into consistent placeholders (`your-username` and ALL_CAPS) and tidy spacing."""
    command = re.sub(r"<(user|you|username|your-username|ns)>(?=/)", "your-username", command)
    command = re.sub(r"<bucket>", "INPUT_BUCKET", command)
    command = re.sub(r"<out-bucket>", "OUTPUT_BUCKET", command)
    command = re.sub(r"<out>", "OUTPUT_DATASET", command)
    command = re.sub(r"(?<![-\w])(your-name|yourname|my-username|username|user)(?=/)", "your-username", command)
    command = re.sub(r"(?<![-\w])(your-input-dataset|input-dataset|my-dataset)(?![-\w])", "INPUT_DATASET", command)
    command = re.sub(r"(?<![-\w])(your-output-dataset|output-dataset|my-output)(?![-\w])", "OUTPUT_DATASET", command)
    command = re.sub(r"(?<![-\w/.:])input output(?![-\w/])", "INPUT_DATASET OUTPUT_DATASET", command)
    command = re.sub(r"your-username/(INPUT_DATASET|OUTPUT_DATASET)", r"\1", command)
    # A shell reads <NAME> as a redirect, so a pasted command would fail before it reached the script.
    command = re.sub(r"<([A-Z][A-Z_]*)>", r"\1", command)
    # Collapse accidental double spaces inside lines while preserving leading 4-space indentation.
    return re.sub(r"(?<=[^ \n]) {2,}", " ", command)


def add_sample_limit(command, arguments):
    """End the command with a small --max-samples when the script has one, so a first run is short and cheap."""
    has_option = any(argument["name"] == "--max-samples" for argument in arguments)
    if not has_option or "--max-samples" in command:
        return command
    return f"{command} --max-samples {FIRST_RUN_SAMPLES}"


def _short_model_slug(model):
    tail = model.split("/")[-1].lower()
    # Keep first two meaningful parts for timm-style names (e.g. vit_small_patch16... -> vit-small).
    parts = re.split(r"[_.-]+", tail)
    return "-".join(parts[:2]) if len(parts) >= 2 else parts[0]


def command_for_model(command, model, script=None):
    """Return the command with --model set to this model, before any --max-samples at the end."""
    if script == "classification/train-timm.py":
        slug = _short_model_slug(model)
        command = command.replace("your-username/beans-convnext", f"your-username/beans-{slug}")
    if re.search(r"--model \S+", command):
        return re.sub(r"--model \S+", f"--model {model}", command)
    limit = re.search(r" --max-samples \d+$", command)
    if limit:
        return f"{command[:limit.start()]} --model {model}{limit.group(0)}"
    return f"{command} --model {model}"


def command_with_extra_flags(command, extra_flags):
    """Append extra flags before any trailing --max-samples."""
    limit = re.search(r" --max-samples \d+$", command)
    if limit:
        return f"{command[:limit.start()]} {extra_flags}{limit.group(0)}"
    return f"{command} {extra_flags}"


def command_problems(recipes):
    """Return the commands that would not run as pasted: template text, or brackets outside quotes."""
    problems = []
    for recipe in recipes:
        if not recipe["command"]:
            continue
        unquoted = re.sub(r"'[^']*'|\"[^\"]*\"", "", recipe["command"])
        found = sorted(set(re.findall(r"[{}<>]", unquoted)))
        if found:
            problems.append(f"{recipe['script']} ({' '.join(found)})")
    return problems


def header_command(url, arguments, documented):
    """Header recipes need no hardware flags, so keep mounts and exposed ports from docs, plus script args."""
    if documented:
        job_flags, script_arguments = documented
        kept = re.findall(r"(?:-v|--volume|--expose-public|--expose)\s+\S+", job_flags)
        return format_command(" \\\n    ".join(["hf jobs uv run", *kept]), url, script_arguments)

    mounts = []
    parts = []
    for argument in arguments:
        name = argument["name"].replace("-", "_")
        if argument["positional"] and PATH_ARGUMENT.search(name):
            mount_point = "/output" if "output" in name else "/input"
            access = "" if "output" in name else ":ro"
            mounts.append(f"-v hf://buckets/your-username/{mount_point[1:]}:{mount_point}{access}")
            parts.append(mount_point)
        elif argument["positional"]:
            parts.append(name.upper())
        elif argument["required"]:
            parts.append(f"{argument['name']} {name.lstrip('_').upper()}")
    return format_command(" \\\n    ".join(["hf jobs uv run", *mounts]), url, " ".join(parts))


def summarize(tree):
    docstring = ast.get_docstring(tree) or ""
    paragraph = " ".join(docstring.strip().split("\n\n")[0].split())
    sentence = re.split(r"(?<!e\.g)(?<!i\.e)(?<=[.!?])\s", paragraph)[0]
    sentence = re.sub(r"^(EXPERIMENTAL:|\[[^\]]*\])\s*", "", sentence).replace("**", "").replace("`", "").replace("*", "")
    if len(sentence) <= 150:
        return sentence
    return sentence[:150].rsplit(" ", 1)[0] + "…"


# One public demo input per task. Commands in these tasks use it in place of the user's own input, so they run
# as pasted and a first run is small. Add a task here when it has a demo input; nothing is needed per recipe.
DEMO_INPUTS = {
    "OCR": {
        "input": "uv-scripts/ocr-demo",
        "about": "seven scanned pages from the uv-scripts/ocr-demo dataset",
        "replace": [
            (r"\bINPUT_DATASET\b", "uv-scripts/ocr-demo"),
            (r"\bOUTPUT_DATASET\b", "your-username/{stem}-demo"),
            (r"hf://buckets/your-username/(?:ocr-input|INPUT_BUCKET):/input:ro", "hf://buckets/uv-scripts/ocr-demo/demo:/input:ro"),
            (r'hf://buckets/your-username/INPUT_BUCKET --io-mode copy --glob "\*\.jp2"', 'hf://buckets/uv-scripts/ocr-demo/pages --io-mode copy --glob "*.jpg"'),
            (r"hf://buckets/your-username/INPUT_BUCKET\b", "hf://buckets/uv-scripts/ocr-demo/demo"),
        ],
    },
    "Transcription": {
        "input": "hf://buckets/uv-scripts/transcription-demo/podcast",
        "about": "a 4-minute NASA podcast clip from the uv-scripts/transcription-demo bucket",
        "replace": [
            (r"hf://buckets/your-username/[\w.-]+:/input:ro", "hf://buckets/uv-scripts/transcription-demo/podcast:/input:ro")
        ],
    },
}
OUTPUT_BUCKET = re.compile(r"hf://buckets/your-username/([\w.-]+)(?:[^\s:]*:/(?:output|out)\b|/[^\s:\"]*)")


def apply_demo_input(recipe):
    """Point the command at its task's demo input. Returns a note for the page, or None if nothing changed."""
    demo = DEMO_INPUTS.get(recipe["task"])
    if not demo or not recipe["command"]:
        return None
    stem = recipe["script"].split("/")[-1].removesuffix(".py")
    command = recipe["command"]
    for pattern, replacement in demo["replace"]:
        command = re.sub(pattern, replacement.format(stem=stem), command)
    if command == recipe["command"]:
        return None
    recipe["command"] = command
    if "hf://buckets/uv-scripts/ocr-demo/pages" in command:
        recipe["demo_input"] = "hf://buckets/uv-scripts/ocr-demo/pages"
        about = "seven scanned pages from the uv-scripts/ocr-demo bucket"
    elif "hf://buckets/uv-scripts/ocr-demo/demo" in command:
        recipe["demo_input"] = "hf://buckets/uv-scripts/ocr-demo/demo"
        about = "seven scanned pages from the uv-scripts/ocr-demo bucket"
    else:
        recipe["demo_input"] = demo["input"]
        about = demo["about"]
    note = f"This command runs on {about}. Replace it with your own data for a real run."
    bucket = OUTPUT_BUCKET.search(command)
    if bucket:
        note += f" Create the output bucket first: hf buckets create your-username/{bucket.group(1)} --private"
    return note


def load_verifications():
    """Load latest smoke-test verification per (script, model_or_None) from maintenance/verifications.jsonl."""
    path = ROOT / "maintenance" / "verifications.jsonl"
    if not path.exists():
        return {}
    latest = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        script = record.get("script")
        if not script:
            continue
        model = record.get("model")
        if not model:
            m = re.search(r"--model\s+([A-Za-z0-9][\w.-]*/[\w.+-]+)", record.get("notes") or "")
            if m:
                model = m.group(1).rstrip(".")
        key = (script, model)
        prev = latest.get(key)
        if prev is None or (record.get("date") or "") >= (prev.get("date") or ""):
            latest[key] = {
                "date": record.get("date"),
                "commit": record.get("commit"),
                "outcome": record.get("outcome"),
                "flavor": record.get("flavor"),
                "image": record.get("image"),
                "job_url": record.get("job_url"),
                "rows": record.get("rows"),
            }
    return latest


def lookup_verification(verifications, script, model, is_default=True):
    """Return verification for a specific (script, model), falling back to script default only for default model."""
    exact = verifications.get((script, model))
    if exact is not None:
        return exact
    if is_default:
        return verifications.get((script, None))
    return None


def resolve_ocr_entry(ocr_catalog, filename):
    """Resolve `variant_of` entries in ocr/models.json so bucket variants inherit parent metadata."""
    entry = ocr_catalog.get(filename)
    if not entry:
        return None
    parent_name = entry.get("variant_of")
    if parent_name and parent_name in ocr_catalog:
        return {**ocr_catalog[parent_name], **entry}
    return entry


def infer_modality(task, script, arguments):
    if script == "classification/train-timm.py":
        return "image"
    if script == "vllm/vlm-classify.py":
        return "image"
    arg_names = {a["name"] for a in arguments}
    if "--image-column" in arg_names:
        return "image"
    return TASK_DEFAULT_MODALITY.get(task, "any")


def infer_io(task, kind, script, command, arguments, modality_override=None):
    """Compute structured I/O metadata for agents and the client-side live configurator."""
    arg_by_name = {a["name"]: a for a in arguments}
    arg_names = set(arg_by_name)
    pos_args = [a for a in arguments if a.get("positional")]
    column_flag = None
    column_default = None
    for candidate in ("--column", "--text-column", "--image-column", "--prompt-column"):
        if candidate in arg_names:
            column_flag = candidate
            column_default = arg_by_name[candidate].get("default")
            break
    image_column_flag = "--image-column" if "--image-column" in arg_names else None
    image_column_default = arg_by_name["--image-column"].get("default") if image_column_flag else None
    split_flag = "--split" if "--split" in arg_names else None
    supports_private = "--private" in arg_names
    supports_max_samples = "--max-samples" in arg_names
    input_modality = modality_override or infer_modality(task, script, arguments)

    input_kind = "other"
    output_kind = "model" if kind == "train" else "other"
    input_token = None
    output_token = None
    output_bucket = None
    supports_local_dir = False
    input_glob_suffix = None

    if command:
        mount_in = re.search(r"(?:-v|--volume)\s+(hf://buckets/[^\s:]+):(/[^\s:]+)(:ro|:rw)?", command)
        mount_out = re.search(r"(?:-v|--volume)\s+(hf://buckets/your-username/([\w.-]+)[^\s:]*):/(?:output|out)\b", command)
        uri_in = re.search(r'"?(hf://buckets/[^\s"]+)"?', command)

        if mount_in:
            input_kind = "bucket_mount"
            input_token = mount_in.group(1)
            # Only read-only input mounts can safely swap in a local folder (which defaults to :ro).
            supports_local_dir = mount_in.group(3) == ":ro"
        elif uri_in and "-v " + uri_in.group(1) not in command and "--volume " + uri_in.group(1) not in command:
            # Bucket URI passed directly as script argument (e.g. saturate/bucket copy mode).
            input_kind = "bucket_uri"
            input_token = uri_in.group(0)
            raw_uri = uri_in.group(1)
            glob_m = re.search(r"(/\*.*)$", raw_uri)
            if glob_m:
                input_glob_suffix = glob_m.group(1)
            after_url = re.split(r"https://\S+\.py\s*(?:\\\n\s*)?", command, maxsplit=1)
            if len(after_url) == 2:
                tokens = [t for t in re.split(r"\s+", after_url[1].replace("\\\n", " ").strip()) if t]
                # Skip an explicit `--` separator before script arguments.
                if tokens and tokens[0] == "--":
                    tokens = tokens[1:]
                if len(tokens) >= 2 and not tokens[1].startswith("-") and not tokens[1].startswith("hf://"):
                    output_token = tokens[1]
                    output_kind = "dataset"
        else:
            # Check --input-dataset <val> or positional arguments after script URL.
            m_flag = re.search(r"--input-dataset\s+(\S+)", command)
            if m_flag:
                input_kind = "dataset"
                input_token = m_flag.group(1)
            else:
                after_url = re.split(r"https://\S+\.py\s*(?:\\\n\s*)?", command, maxsplit=1)
                if len(after_url) == 2:
                    tokens = [t for t in re.split(r"\s+", after_url[1].replace("\\\n", " ").strip()) if t]
                    # Skip an explicit `--` separator before script arguments.
                    if tokens and tokens[0] == "--":
                        tokens = tokens[1:]
                    if tokens and not tokens[0].startswith("-") and tokens[0] not in ("publish", "/input", "/in"):
                        input_kind = "dataset"
                        input_token = tokens[0]
                        # Handle 3-positional (dataset, column, output_repo) vs 2-positional (dataset, output_repo).
                        if (
                            len(pos_args) >= 3
                            and "column" in pos_args[1]["name"].lower()
                            and len(tokens) >= 3
                            and not tokens[2].startswith("-")
                        ):
                            output_token = tokens[2]
                        elif len(tokens) >= 2 and not tokens[1].startswith("-"):
                            output_token = tokens[1]

        if mount_out:
            output_kind = "bucket_mount"
            output_token = mount_out.group(1)
            output_bucket = mount_out.group(2)
        elif re.search(r"hf://buckets/your-username/([\w.-]+)", command):
            m_all = list(re.finditer(r"hf://buckets/your-username/([\w.-]+)(?:/[^\s:\"]*)?", command))
            if m_all:
                last_m = m_all[-1]
                if last_m.group(0) != input_token:
                    output_kind = "bucket_uri"
                    output_token = last_m.group(0)
                    output_bucket = last_m.group(1)
        elif "--output-dataset" in command:
            m_out = re.search(r"--output-dataset\s+(\S+)", command)
            if m_out:
                output_kind = "dataset"
                output_token = m_out.group(1)
        elif output_token and output_kind == "other":
            output_kind = "dataset"

    return {
        "input_kind": input_kind,
        "output_kind": output_kind,
        "input_modality": input_modality,
        "column_flag": column_flag,
        "column_default": column_default,
        "image_column_flag": image_column_flag,
        "image_column_default": image_column_default,
        "split_flag": split_flag,
        "supports_private": supports_private,
        "supports_max_samples": supports_max_samples,
        "supports_local_dir": supports_local_dir,
        "input_token": input_token,
        "input_glob_suffix": input_glob_suffix,
        "output_token": output_token,
        "output_bucket": output_bucket,
    }


def _language_summary(languages):
    if not isinstance(languages, dict):
        return None
    parts = []
    if languages.get("count"):
        parts.append(str(languages["count"]))
    if languages.get("evidence") == "english-only":
        parts.append("English only")
    if languages.get("notes"):
        parts.append(languages["notes"])
    return " — ".join(parts) if parts else None


def load_recipes():
    ocr_catalog = json.loads((ROOT / "ocr" / "models.json").read_text())
    verifications = load_verifications()
    recipes = []
    for folder, task in TASKS.items():
        for path in sorted((ROOT / folder).glob("*.py")):
            script = f"{folder}/{path.name}"
            if SKIP_SCRIPT.search(path.name) or script in BROKEN or script in SUPERSEDED:
                continue
            text = path.read_text()
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            constants, arguments = read_arguments(tree)
            models = find_models(constants, arguments)
            support = None
            ocr_meta = {}
            if folder == "ocr":
                entry = resolve_ocr_entry(ocr_catalog, path.name)
                if not entry or entry.get("support") not in OCR_SUPPORT_LEVELS:
                    continue
                model_label = entry.get("model_id") or entry.get("model_name")
                if not model_label:
                    continue
                support = entry["support"]
                models = [model_label]
                ocr_meta = {
                    "license": entry.get("license"),
                    "languages": entry.get("languages"),
                    "backend": entry.get("backend"),
                    "output": entry.get("output"),
                    "support_note": entry.get("support_note"),
                }
            if not models:
                continue

            url = f"{HUB_BASE}/{folder}/raw/main/{path.name}"
            jobs_header = read_header(text)
            documented = first_documented_command(text, tree, path.name, url)
            if jobs_header:
                command, source = header_command(url, arguments, documented), "header"
            elif documented:
                command, source = format_command(documented[0], url, documented[1]), "documented"
            else:
                command, source = None, "flags-needed"
            if command:
                command = add_sample_limit(command, arguments)

            is_training = path.name.startswith(("train-", "finetune"))
            is_tested = source == "header" or script in SMOKE_TESTED_EXAMPLES
            is_hub_model = all(m not in NOT_HUB_MODELS and MODEL_ID.match(m) for m in models)
            declared = is_hub_model and is_tested and not is_training and support != "experimental" and script not in NOT_DECLARED
            image = jobs_header.get("image")
            flavor = jobs_header.get("flavor")
            if not flavor and command:
                m_fl = re.search(r"--flavor\s+(\S+)", command)
                if m_fl:
                    flavor = m_fl.group(1)
            recipe_task = TRAINING_TASK if is_training else task
            kind = "train" if is_training else "run"
            recipe = {
                "kind": kind,
                "task": recipe_task,
                "script": script,
                "repo": f"uv-scripts/{folder}",
                "page": f"{HUB_BASE}/{folder}/blob/main/{path.name}",
                "url": url,
                "models": models,
                "hub_model": is_hub_model,
                "support": support,
                "source": source,
                "flavor": flavor,
                "timeout": jobs_header.get("timeout"),
                "image": image,
                "fast_image": bool(image and image.startswith("cr.hf.co/")),
                "jobs_config": jobs_header or None,
                "command": command,
                "summary": summarize(tree),
                "declared": declared,
                "demo_input": None,
                "args": arguments,
                "verification": lookup_verification(verifications, script, models[0], is_default=True),
                **{k: v for k, v in ocr_meta.items() if v is not None},
            }
            recipe["demo_note"] = apply_demo_input(recipe)
            recipe["io"] = infer_io(recipe_task, kind, script, recipe["command"], arguments)
            recipes.append(recipe)

            for tested_model in TESTED_MODELS.get(script, []):
                has_model_option = any(argument["name"] == "--model" for argument in arguments)
                if not command or not has_model_option:
                    sys.exit(f"TESTED_MODELS: {script} needs a command and a --model option")
                variant_cmd = command_for_model(recipe["command"], tested_model, script=script)
                variant = {
                    **recipe,
                    "models": [tested_model],
                    "hub_model": tested_model not in NOT_HUB_MODELS and bool(MODEL_ID.match(tested_model)),
                    "command": variant_cmd,
                    "verification": lookup_verification(verifications, script, tested_model, is_default=False),
                    "io": infer_io(recipe_task, kind, script, variant_cmd, arguments),
                }
                recipes.append(variant)

            for variant_model, extra_flags in MODEL_VARIANTS.get(script, []):
                if not recipe["command"]:
                    continue
                variant_cmd = command_with_extra_flags(recipe["command"], extra_flags)
                variant = {
                    **recipe,
                    "models": [variant_model],
                    "hub_model": variant_model not in NOT_HUB_MODELS and bool(MODEL_ID.match(variant_model)),
                    "command": variant_cmd,
                    "verification": lookup_verification(verifications, script, variant_model, is_default=False),
                    "io": infer_io(recipe_task, kind, script, variant_cmd, arguments),
                }
                recipes.append(variant)

    # Promote Data tools into first-class searchable/runnable recipes.
    for tool in DATA_TOOL_RECIPES:
        script = tool["script"]
        folder, filename = script.split("/", 1)
        path = ROOT / script
        if not path.exists():
            continue
        text = path.read_text()
        try:
            tree = ast.parse(text)
            _, arguments = read_arguments(tree)
            summary = summarize(tree)
        except SyntaxError:
            arguments = []
            summary = DATA_TOOLS.get(folder, "")
        jobs_header = read_header(text)
        command = add_sample_limit(normalize_placeholders(tool["command"]), arguments)
        recipes.append({
            "kind": "tool",
            "task": DATA_TOOLS_TASK,
            "script": script,
            "repo": f"uv-scripts/{folder}",
            "page": f"{HUB_BASE}/{folder}/blob/main/{filename}",
            "url": f"{HUB_BASE}/{folder}/raw/main/{filename}",
            "models": [tool["name"]],
            "hub_model": False,
            "support": None,
            "source": "header" if jobs_header else "documented",
            "flavor": jobs_header.get("flavor") or tool.get("flavor"),
            "timeout": jobs_header.get("timeout"),
            "image": jobs_header.get("image"),
            "fast_image": bool((jobs_header.get("image") or "").startswith("cr.hf.co/")),
            "jobs_config": jobs_header or None,
            "command": command,
            "summary": summary,
            "declared": False,
            "demo_input": None,
            "demo_note": None,
            "args": arguments,
            "verification": lookup_verification(verifications, script, None, is_default=True),
            "io": infer_io(
                DATA_TOOLS_TASK, "tool", script, command, arguments,
                modality_override=tool.get("input_modality"),
            ),
        })

    return recipes


def declared_models(recipes):
    return sorted(
        {model for recipe in recipes if recipe["declared"] and recipe.get("hub_model", True) for model in recipe["models"]},
        key=str.lower,
    )


def rank(recipe):
    """Lead with the most dependable recipe for a model."""
    return (
        recipe["support"] == "experimental",
        recipe["source"] != "header",
        recipe["source"] == "flags-needed",
        bool(ALTERNATIVE_SCRIPT.search(recipe["script"])),
        recipe["script"],
    )


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def short_date(iso_date):
    if not iso_date or len(iso_date) < 10:
        return ""
    month = int(iso_date[5:7])
    day = int(iso_date[8:10])
    return f"{MONTHS[month - 1]} {day}"


def date_html(created):
    """Month and year the model was created on the Hub, such as "Nov 2026"."""
    if not created:
        return ""
    year, month = created[:4], int(created[5:7])
    label = f"{MONTHS[month - 1]} {year}"
    return f'<span class="date muted" title="Created on the Hub on {created}">{label}</span>'


def size_label(parameters):
    """Parameter count from the Hub, such as "509M" or "3.3B", or "" when the Hub has none."""
    if not parameters:
        return ""
    if parameters >= 10e9:
        return f"{round(parameters / 1e9)}B"
    if parameters >= 1e9:
        return f"{parameters / 1e9:.1f}B"
    return f"{round(parameters / 1e6)}M"


def _license_warning(recipe):
    lic = recipe.get("license")
    if not lic or lic.lower() in PERMISSIVE_LICENSES:
        return None
    return f"Licence: {lic} — check model terms before commercial use."


def recipe_html(recipe, model_label):
    status = STATUS[recipe["source"]]
    if recipe["support"] == "experimental":
        status += ", experimental"
    status_class = "warn" if recipe["source"] == "flags-needed" else "muted"
    name = recipe["script"].split("/")[-1]

    meta_parts = [f'<a href="{html.escape(recipe["page"])}"><code>{html.escape(name)}</code></a>']
    if recipe["flavor"]:
        meta_parts.append(
            f'<span class="flavor-tag" data-flavor="{html.escape(recipe["flavor"])}">'
            f'{html.escape(recipe["flavor"])}'
            f'<span class="price" data-flavor="{html.escape(recipe["flavor"])}"></span>'
            f'<span class="avail" data-flavor="{html.escape(recipe["flavor"])}"></span>'
            f'</span>'
        )
    else:
        meta_parts.append(f'<span class="{status_class}">{html.escape(status)}</span>')

    if recipe.get("fast_image"):
        meta_parts.append('<span class="tag-fast" title="Uses a prebuilt cr.hf.co/uv-scripts container image for fast startup">cr.hf.co</span>')

    ver = recipe.get("verification")
    if ver and ver.get("outcome") == "pass" and ver.get("date"):
        v_label = f'Verified {short_date(ver["date"])} ✓'
        if ver.get("job_url"):
            meta_parts.append(f'<a class="tag-verified" href="{html.escape(ver["job_url"])}" title="Last smoke-tested Job on {html.escape(ver["date"])}">{html.escape(v_label)}</a>')
        else:
            meta_parts.append(f'<span class="tag-verified">{html.escape(v_label)}</span>')

    if recipe["support"] == "experimental":
        meta_parts.append('<span class="warn">experimental</span>')

    summary = f'<p class="muted recipe-desc">{html.escape(recipe["summary"])}</p>' if recipe["summary"] else ""
    notes = []
    if recipe.get("support_note"):
        notes.append(recipe["support_note"])
    lic_warn = _license_warning(recipe)
    if lic_warn:
        notes.append(lic_warn)
    note_html = "".join(f'<p class="small warn recipe-note">{html.escape(n)}</p>' for n in notes)

    if recipe["source"] == "flags-needed":
        body = (
            f'<div class="cmd-wrap">'
            f'<div class="cmd-bar"><span class="cmd-meta">{" · ".join(meta_parts)}</span>'
            f'<span class="cmd-actions"><button class="copy-agent" data-model="{html.escape(model_label)}" '
            f'data-script="{html.escape(recipe["script"])}" data-url="{html.escape(recipe["url"])}">Copy for agent</button></span></div>'
            f'<p class="small flags-msg"><a href="{html.escape(recipe["page"])}">Read the script</a> for its options. There is no ready-made command yet.</p>'
            f'</div>'
        )
    else:
        io_json = html.escape(json.dumps(recipe.get("io") or {}, separators=(",", ":")))
        demo_note = f'<p class="small muted recipe-foot">{html.escape(recipe["demo_note"])}</p>' if recipe.get("demo_note") else ""
        swap_slot = (
            f'<span class="swap-slot" data-flavor="{html.escape(recipe["flavor"])}"></span>'
            if recipe["flavor"]
            else ""
        )
        body = (
            f'<div class="cmd-wrap" data-io="{io_json}" data-model="{html.escape(model_label)}" '
            f'data-script="{html.escape(recipe["script"])}" data-url="{html.escape(recipe["url"])}" '
            f'data-flavor="{html.escape(recipe["flavor"] or "")}" data-kind="{html.escape(recipe["kind"])}">'
            f'<div class="cmd-bar">'
            f'<span class="cmd-meta">{" · ".join(meta_parts)} · <a href="https://huggingface.co/datasets/{html.escape(recipe["repo"])}">{html.escape(recipe["repo"])}</a></span>'
            f'<span class="cmd-actions">{swap_slot}'
            f'<button class="copy-agent" type="button">Copy for agent</button>'
            f'<button class="copy" type="button">Copy</button>'
            f'</span></div>'
            f'<pre data-base="{html.escape(recipe["command"])}">{html.escape(recipe["command"])}</pre>'
            f'</div>'
            f'{demo_note}'
        )
    return f'<div class="recipe">{summary}{note_html}{body}</div>'


def _format_model_name(model, hub_model):
    if hub_model and "/" in model:
        org, repo = model.split("/", 1)
        return f'<span class="org">{html.escape(org)}/</span><strong>{html.escape(repo)}</strong>'
    return f'<strong>{html.escape(model)}</strong>'


def is_verified_pass(recipe):
    ver = recipe.get("verification")
    return bool(ver and ver.get("outcome") == "pass" and ver.get("date"))


def model_row_html(task, model, recipes, hub, extra):
    ranked = sorted(recipes, key=rank)
    best = ranked[0]
    info = hub.get(model, {})
    hub_model = best.get("hub_model", True)
    verified = any(is_verified_pass(r) for r in ranked)

    meta_bits = []
    size = size_label(info.get("parameters"))
    if size:
        meta_bits.append(size)
    if best["source"] == "flags-needed":
        meta_bits.append(ROW_STATUS["flags-needed"])
    elif best.get("flavor") == "cpu-upgrade" or best.get("flavor") == "cpu-basic":
        meta_bits.append("CPU")
    if verified:
        meta_bits.append("✓")
    row_status = " · ".join(meta_bits)
    row_class = "warn" if best["source"] == "flags-needed" else "muted"
    description = f'<span class="desc muted">{html.escape(best["summary"])}</span>' if best["summary"] else ""

    extra_terms = []
    for r in ranked:
        extra_terms.append(r["script"])
        extra_terms.append(r["summary"] or "")
        if r.get("flavor"):
            extra_terms.append(r["flavor"])
        if r.get("backend"):
            extra_terms.append(r["backend"])
        if r.get("output"):
            extra_terms.append(r["output"])
        if r.get("license"):
            extra_terms.append(r["license"])
        if r.get("fast_image"):
            extra_terms.append("cr.hf.co container")
        lang_text = _language_summary(r.get("languages"))
        if lang_text:
            extra_terms.append(lang_text)
        io_meta = r.get("io") or {}
        if io_meta.get("input_kind"):
            extra_terms.append(io_meta["input_kind"].replace("_", " "))
    search_text = " ".join([model, task, *extra_terms]).lower()

    modalities = sorted({(r.get("io") or {}).get("input_modality", "any") for r in ranked})
    modality_attr = ",".join(modalities)

    encoded_model = urllib.parse.quote(model, safe="/")
    if hub_model:
        link_html = (
            f'<p class="model-link small muted"><a href="https://huggingface.co/{html.escape(model)}">Open the model page</a>'
            f' · <a href="{SPACE_URL}?model={html.escape(encoded_model)}">Link to this model</a></p>'
        )
    elif model in EXTERNAL_MODEL_LINKS:
        ext_label, ext_url = EXTERNAL_MODEL_LINKS[model]
        link_html = (
            f'<p class="model-link small muted"><a href="{html.escape(ext_url)}">{html.escape(ext_label)}</a>'
            f' · <a href="{SPACE_URL}?model={html.escape(encoded_model)}">Link to this recipe</a></p>'
        )
    else:
        link_html = (
            f'<p class="model-link small muted"><a href="https://huggingface.co/datasets/{html.escape(best["repo"])}">Open {html.escape(best["repo"])}</a>'
            f' · <a href="{SPACE_URL}?model={html.escape(encoded_model)}">Link to this tool</a></p>'
        )

    others = ranked[1:]
    more = ""
    if others:
        label = f"{len(others)} more recipe{'s' if len(others) > 1 else ''}"
        more = (
            f'<details class="more"><summary>{label}</summary>'
            + "".join(recipe_html(recipe, model) for recipe in others)
            + "</details>"
        )

    return (
        f'<li data-task="{html.escape(task)}" data-model="{html.escape(model.lower())}" '
        f'data-modality="{html.escape(modality_attr)}" data-text="{html.escape(search_text)}"'
        + (' data-verified="1"' if verified else "")
        + (' data-extra="1"' if extra else "")
        + '><details>'
        f'<summary><span class="name">{_format_model_name(model, hub_model)}</span>'
        f'<span class="row-meta"><span class="state {row_class}">{html.escape(row_status)}</span>'
        f'{date_html(info.get("created"))}</span>{description}</summary>'
        + link_html
        + recipe_html(best, model)
        + more
        + "</details></li>"
    )


ROWS_SHOWN = 5  # per task, before "Show N more"; search and task filters show every row


def quick_picks_html(task, present_models):
    picks = [(label, model) for label, model in QUICK_PICKS.get(task, []) if model in present_models]
    if not picks:
        return ""
    links = " · ".join(
        f'<button type="button" class="qpick" data-jump="{html.escape(model.lower())}">'
        f'{html.escape(label)} <span class="muted">({html.escape(model.split("/")[-1])})</span></button>'
        for label, model in picks
    )
    return f'<p class="qpicks small muted" data-qpicks="{html.escape(task)}">Quick picks: {links}</p>'


def render_jsonld(entries):
    items = []
    seen = set()
    for task in TASK_ORDER:
        models = sorted((model for entry_task, model in entries if entry_task == task), key=str.lower)
        for model in models:
            if model in seen:
                continue
            seen.add(model)
            encoded = urllib.parse.quote(model, safe="/")
            items.append({
                "@type": "ListItem",
                "position": len(items) + 1,
                "name": f"{model} ({task})",
                "url": f"{SPACE_URL}?model={encoded}",
            })
    payload = {
        "@context": "https://schema.org",
        "@type": "WebSite",
        "name": "Run on Jobs",
        "url": f"{STATIC_SPACE_URL}/",
        "description": "Batch-run open Hugging Face models over your own data on HF Jobs with one hf jobs uv run command.",
        "mainEntity": {
            "@type": "ItemList",
            "numberOfItems": len(items),
            "itemListElement": items,
        },
    }
    raw = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return f'<script type="application/ld+json">{raw}</script>'


def render_index(recipes, hub):
    template = (ROOT / "tools" / "run-on-jobs-template.html").read_text()
    entries = {}
    for recipe in recipes:
        for model in recipe["models"]:
            entries.setdefault((recipe["task"], model), []).append(recipe)

    groups = []
    used_tasks = []
    verified_rows = 0
    for task in TASK_ORDER:
        models = sorted((model for entry_task, model in entries if entry_task == task), key=str.lower)
        # Newest first. The sort is stable, so models with the same date (or no date) stay alphabetical.
        models = sorted(models, key=lambda model: hub.get(model, {}).get("created") or "", reverse=True)
        if not models:
            continue
        used_tasks.append((task, len(models)))
        verified_rows += sum(
            1 for model in models if any(is_verified_pass(r) for r in entries[(task, model)])
        )
        rows = "".join(
            model_row_html(task, model, entries[(task, model)], hub, extra=index >= ROWS_SHOWN)
            for index, model in enumerate(models)
        )
        hidden = len(models) - ROWS_SHOWN
        more = f'<button class="show-more" hidden>Show {hidden} more</button>' if hidden > 0 else ""
        qp = quick_picks_html(task, set(models))
        groups.append(
            f'<section data-group data-group-task="{html.escape(task)}">'
            f'<h2>{html.escape(task)}</h2>{qp}<ul class="models">{rows}</ul>{more}</section>'
        )

    filters = (
        '<button type="button" data-task="All" aria-pressed="true">All</button>'
        + "".join(
            f'<button type="button" data-task="{html.escape(task)}" aria-pressed="false">{html.escape(task)} <span class="count">{count}</span></button>'
            for task, count in used_tasks
        )
        + f'<button type="button" id="filter-verified" class="filter-chip" aria-pressed="false" '
        f'title="Show only models with a passing HF Jobs smoke-test receipt">✓ Verified <span class="count">{verified_rows}</span></button>'
    )
    return (
        template.replace("{{JSONLD}}", render_jsonld(entries))
        .replace("{{FILTERS}}", filters)
        .replace("{{GROUPS}}", "".join(groups))
    )


def declared_datasets(recipes):
    return sorted({r["repo"] for r in recipes} | {"uv-scripts/ocr-demo"}, key=str.lower)


def render_readme(recipes):
    model_lines = "\n".join(f"  - {model}" for model in declared_models(recipes))
    dataset_lines = "\n".join(f"  - {ds}" for ds in declared_datasets(recipes))
    tag_lines = "\n".join(f"  - {tag}" for tag in SPACE_TAGS)
    return f"""---
title: Run on Jobs
emoji: ⚡
colorFrom: pink
colorTo: yellow
sdk: static
pinned: false
short_description: Batch-run this model on your own data with HF Jobs
tags:
{tag_lines}
datasets:
{dataset_lines}
models:
{model_lines}
---

# Run on Jobs

A catalogue of [uv-scripts](https://huggingface.co/uv-scripts) recipes: one command runs a model over your own data on [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs).

## Direct URLs

- **Interactive site (direct, no iframe):** {STATIC_SPACE_URL}/
- **LLM index (`llms.txt`):** [{STATIC_SPACE_URL}/llms.txt]({STATIC_SPACE_URL}/llms.txt) · [Hub raw]({SPACE_URL}/raw/main/llms.txt)
- **Agent instructions (`AGENTS.md`):** [{STATIC_SPACE_URL}/AGENTS.md]({STATIC_SPACE_URL}/AGENTS.md) · [Hub raw]({SPACE_URL}/raw/main/AGENTS.md)
- **Recipe catalog JSON (`recipes.json`):** [{STATIC_SPACE_URL}/recipes.json]({STATIC_SPACE_URL}/recipes.json) · [Hub raw]({SPACE_URL}/raw/main/recipes.json)
- **Sitemap (`sitemap.xml`):** [{STATIC_SPACE_URL}/sitemap.xml]({STATIC_SPACE_URL}/sitemap.xml)

This Space is generated from [davanstrien/uv-scripts](https://github.com/davanstrien/uv-scripts). To change it, edit the recipes or `tools/build-catalog.py` there.
"""


def render_agents():
    return """# Run a model on Hugging Face Jobs

Each recipe is one script, run from its URL with `hf jobs uv run`. There is nothing to clone or install except the `hf` CLI.

## Set up

- Check `hf version` (needs 1.32+; 2.7.0+ recommended for hardware availability, `--scheduling-timeout`, and `hf billing credits`). If missing: `curl -LsSf https://hf.co/cli/install.sh | bash`, then `hf auth login`.
- Jobs need pay-as-you-go credit, and each job costs money. Check balance with `hf billing credits info` (or generate a top-up link with `hf billing credits purchase-link <amount>`), and confirm with the user before starting a paid job.
- The CLI is the current reference: `hf --help`, `hf jobs uv run --help`, `hf jobs hardware`. To install the Hugging Face CLI skill, run `hf skills add`.

## Find a recipe

- Fetch the catalog in one call: `hf download uv-scripts/run-on-jobs recipes.json --repo-type space` (or `curl -sL https://huggingface.co/spaces/uv-scripts/run-on-jobs/raw/main/recipes.json`).
- Look up the model in `recipes[].models`. Every recipe carries:
  - `command`: ready-to-edit `hf jobs uv run` command (with `--max-samples 10` where supported).
  - `args`: full CLI argument schema parsed from the script (`name`, `flags`, `positional`, `required`, `type`, `default`, `choices`, `help`) — you usually do not need to `curl` the script source.
  - `jobs_config`: the script's `[tool.hf-jobs]` launch defaults (`flavor`, `image`, `python`, `timeout`, `secrets`, `env`, `volumes`, `name`, `namespace`, `network_group`, `network_aliases`, `labels` — the CLI v2.7.0 header schema). `fast_image: true` means it uses a prebuilt `cr.hf.co/uv-scripts/*` container image.
  - `io`: structured I/O contract (`input_kind`, `output_kind`, `input_modality`, `column_flag`, `split_flag`, `supports_private`, `supports_max_samples`, `supports_local_dir`).
  - `verification`: latest smoke-test receipt (`date`, `outcome`, `flavor`, `job_url`) when available.
  - `license`, `languages`, `support_note`: present on OCR recipes where relevant.
- To send a person to one model, link to `https://huggingface.co/spaces/uv-scripts/run-on-jobs?model=<org>/<name>`. The page opens at that model.
- `kind`: `run` applies a model to data; `train` fine-tunes one; `tool` is a model-free data tool.
- `demo_input`: set when `command` reads a small public demo input instead of the user's data. Run it as is to try the recipe, then replace that input with the user's data.
- `model_created`: the date each model was created on the Hub (YYYY-MM-DD), to find the newest.
- `source`: `header` carries its launch settings; `documented` is an example from the script's docs; `flags-needed` has no command, so read `args` or the script first (`curl -s <url> | head -100`).
- Fuller guides: [uv-recipes](https://github.com/davanstrien/uv-scripts/tree/main/skills/uv-recipes) and, for few-shot fine-tuning, [setfit-on-jobs](https://github.com/davanstrien/uv-scripts/tree/main/skills/setfit-on-jobs).

## Run it

Start from the recipe's `command` field. Most recipes go from dataset to dataset:

    hf jobs uv run --label via=run-on-jobs <url> <input-dataset> <output-dataset> --max-samples 10

Recipes that read files use mounts — either a Storage Bucket or a local directory (synced automatically):

    hf jobs uv run -v ./my-files:/input:ro -v hf://buckets/<user>/<output>:/output <url> /input /output

- Preview for free with `--dry-run`, and check live availability with `hf jobs hardware`. If the default flavor shows `low` availability (e.g. `a100-large`), pass `--scheduling-timeout 5m` or switch to an available flavor (such as `--flavor rtx-pro-6000`).
- Flags before the URL configure the job and override the header, such as `--flavor`, `--timeout`, `--scheduling-timeout`, and `--label via=run-on-jobs`. Flags after it go to the script. If a script flag has the same name as a job flag, put `--` before the URL.
- Commands set `--max-samples 10` where the script has it. Remove it for a full run, and add `--private` if the output shouldn't be public.

## Check it

- Use `--detach` for long runs, then `hf jobs logs -f <id>`, `hf jobs wait <id>`, or `hf jobs inspect <id>`. `hf jobs cancel <id>` stops one; `hf jobs rerun <id>` re-runs a spec.
- Look at the output rows. A completed job doesn't prove they're correct.
"""


def render_llms_txt(recipes):
    tasks = sorted({r["task"] for r in recipes}, key=lambda t: TASK_ORDER.index(t) if t in TASK_ORDER else 99)
    return f"""# Run on Jobs (uv-scripts)

> Batch-run open Hugging Face models (OCR, transcription, embeddings, fine-tuning, object detection, video, and data tools) on Hugging Face Jobs with one `hf jobs uv run` command.

- {len(recipes)} recipes across {len(tasks)} tasks ({", ".join(tasks)}), {len(declared_models(recipes))} Hub models declared.
- No repo clone or local GPU required — every recipe is a single PEP 723 Python file run directly from its Hub URL.

## Agent entry points

- [Agent instructions]({STATIC_SPACE_URL}/AGENTS.md) ([Hub raw]({SPACE_URL}/raw/main/AGENTS.md)): Setup, CLI v2.7.0 flags (`hf jobs hardware`, `--scheduling-timeout`, `hf billing credits`, local-dir mounts), and verification steps.
- [Machine-readable recipe manifest]({STATIC_SPACE_URL}/recipes.json) ([Hub raw]({SPACE_URL}/raw/main/recipes.json)): Every recipe's `command`, parsed `args` schema, `[tool.hf-jobs]` `jobs_config`, `io` contract, `verification` receipts, and `model_created` dates.
- [Interactive Space]({SPACE_URL}) ([direct]({STATIC_SPACE_URL}/)): Deep-link any model with `?model=<org>/<name>`.
- [Sitemap]({STATIC_SPACE_URL}/sitemap.xml): Canonical static URLs for this Space.

## Source repositories

- [davanstrien/uv-scripts](https://github.com/davanstrien/uv-scripts): Authoritative recipe source and `tools/build-catalog.py`.
- [uv-scripts organization on Hugging Face](https://huggingface.co/uv-scripts): Synced per-task script repos and prebuilt `cr.hf.co/uv-scripts/*` container images.
"""


def render_sitemap(recipes):
    latest_date = max(
        (
            ver["date"]
            for recipe in recipes
            for ver in [recipe.get("verification") or {}]
            if ver.get("outcome") == "pass" and ver.get("date")
        ),
        default=None,
    )

    urls = [
        f"{STATIC_SPACE_URL}/",
        f"{STATIC_SPACE_URL}/llms.txt",
        f"{STATIC_SPACE_URL}/AGENTS.md",
        f"{STATIC_SPACE_URL}/recipes.json",
    ]

    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    for loc in urls:
        lines.append("  <url>")
        lines.append(f"    <loc>{html.escape(loc)}</loc>")
        if latest_date:
            lines.append(f"    <lastmod>{html.escape(latest_date)}</lastmod>")
        lines.append("  </url>")
    lines.append("</urlset>")
    return "\n".join(lines) + "\n"


def generate(recipes, hub):
    catalog = {
        "schema_version": 2,
        "recipes": [
            {
                **{key: value for key, value in recipe.items() if key != "demo_note"},
                "model_created": {
                    model: hub.get(model, {}).get("created")
                    for model in recipe["models"]
                    if recipe.get("hub_model", True)
                },
            }
            for recipe in sorted(recipes, key=lambda recipe: (recipe["script"], recipe["models"][0]))
        ],
        "data_tools": [{"repo": f"uv-scripts/{folder}", "description": label} for folder, label in DATA_TOOLS.items()],
    }
    return {
        "index.html": render_index(recipes, hub),
        "README.md": render_readme(recipes),
        "AGENTS.md": render_agents(),
        "llms.txt": render_llms_txt(recipes),
        "sitemap.xml": render_sitemap(recipes),
        "recipes.json": json.dumps(catalog, indent=1, ensure_ascii=False) + "\n",
    }


def all_models(recipes):
    return sorted(
        {model for recipe in recipes if recipe.get("hub_model", True) for model in recipe["models"]},
        key=str.lower,
    )


def fetch_model(model):
    """Return ({"created": date or None, "parameters": count or None}, error or None) for one model."""
    last_error = None
    for _ in range(2):
        try:
            with urllib.request.urlopen(f"https://huggingface.co/api/models/{model}", timeout=30) as response:
                info = json.load(response)
            created = info.get("createdAt", "")[:10] or None
            parameters = (info.get("safetensors") or {}).get("total")
            return {"created": created, "parameters": parameters}, None
        except urllib.error.HTTPError as error:
            return {}, f"HTTP {error.code}"
        except (urllib.error.URLError, TimeoutError) as error:
            last_error = f"no response: {error}"
    return {}, last_error


def fetch_models(recipes):
    """Look up every Hub model. Returns {model: (info, error or None)}; see fetch_model."""
    models = [model for model in all_models(recipes) if model not in NOT_HUB_MODELS]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        return dict(zip(models, pool.map(fetch_model, models)))


def verify_models(recipes, hub_info):
    missing = []
    for model in declared_models(recipes):
        _, error = hub_info.get(model, ({}, "not looked up"))
        if error:
            missing.append(f"{model} ({error})")
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify-models", action="store_true", help="Check that declared models exist on the Hub")
    parser.add_argument("--offline", action="store_true", help="Skip Hub API model metadata lookups")
    args = parser.parse_args()

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    shutil.copytree(ROOT / "tools" / "run-on-jobs-assets", OUTPUT_DIR / "assets")
    shutil.copy(ROOT / "assets" / "uv-scripts-logo.svg", OUTPUT_DIR / "assets" / "logo.svg")
    recipes = load_recipes()
    hub_info = {} if args.offline else fetch_models(recipes)
    hub = {model: info for model, (info, _) in hub_info.items()}
    for name, content in generate(recipes, hub).items():
        (OUTPUT_DIR / name).write_text(content)

    dated = sum(1 for info in hub.values() if info.get("created"))
    print(f"{len(recipes)} recipes, {len(declared_models(recipes))} declared models, {dated} with a Hub date")
    problems = command_problems(recipes)
    if problems:
        print("Commands that would not run as pasted:", ", ".join(problems))
        return 1
    if args.verify_models:
        missing = verify_models(recipes, hub_info)
        if missing:
            print("Declared models not found:", ", ".join(missing))
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
