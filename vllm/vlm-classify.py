# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "datasets",
#     "huggingface-hub",
#     "pillow",
#     "toolz",
#     "tqdm",
# ]
#
# [tool.hf-jobs]
# # vllm, torch and transformers come from the image (PYTHONPATH). Listing them above makes uv
# # install newer PyPI copies plus their deps. PYTHONPATH shadows the copies, but the current
# # flashinfer-python wheel (0.7.2.post1) also ships a top-level b12x module that the image lacks.
# # The image's vllm imports it and crashes (missing flashinfer/experimental/b12x/_api.py).
# # Seen on v0.32.0 (2026-11-05); re-test before moving the tag. Local GPU: uv run --with vllm.
# image = "cr.hf.co/vllm/vllm:v0.32.0"
# python = "/usr/bin/python3"
# env = { PYTHONPATH = "/usr/local/lib/python3.12/dist-packages" }
# flavor = "l40sx1"
# secrets = ["HF_TOKEN"]
# timeout = "1h"
# ///

"""
Classify images using Vision Language Models with vLLM.

This script processes images through VLMs to classify them into user-defined categories,
using vLLM's StructuredOutputsParams for structured output.

Examples:
    # Local GPU (Linux + CUDA): the header leaves vllm/torch/transformers to
    # the HF Jobs image, so add vllm with --with.
    # Basic classification
    uv run --with vllm vlm-classify.py \\
        username/input-dataset \\
        username/output-dataset \\
        --classes "document,photo,diagram,other"
    
    # With custom prompt and model
    uv run --with vllm vlm-classify.py \\
        username/input-dataset \\
        username/output-dataset \\
        --classes "index-card,manuscript,title-page,other" \\
        --prompt "What type of historical document is this?" \\
        --model Qwen/Qwen2-VL-7B-Instruct
    
    # Quick test with sample limit
    uv run --with vllm vlm-classify.py \\
        davanstrien/sloane-index-cards \\
        username/test-output \\
        --classes "index,content,other" \\
        --max-samples 10
"""

import argparse
import base64
import io
import logging
import os
import sys
from collections import Counter
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from PIL import Image
from datasets import load_dataset
from huggingface_hub import login
from toolz import partition_all
from tqdm.auto import tqdm

if TYPE_CHECKING:
    from vllm import LLM, SamplingParams

# torch and vllm are imported inside main(), so `uv run vlm-classify.py --help` works
# without them. On HF Jobs they come from the vLLM image (see the header).

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def image_to_data_uri(
    image: Union[Image.Image, Dict[str, Any]], max_size: Optional[int] = None
) -> str:
    """Convert image to base64 data URI for VLM processing.

    Args:
        image: PIL Image or dict with image bytes
        max_size: Optional maximum dimension (width or height) to resize to.
                 Preserves aspect ratio using thumbnail method.
    """
    if isinstance(image, Image.Image):
        pil_img = image
    elif isinstance(image, dict) and "bytes" in image:
        pil_img = Image.open(io.BytesIO(image["bytes"]))
    else:
        raise ValueError(f"Unsupported image type: {type(image)}")

    # Resize if max_size is specified and image exceeds it
    if max_size and (pil_img.width > max_size or pil_img.height > max_size):
        # Use thumbnail to preserve aspect ratio
        pil_img = pil_img.copy()  # Don't modify original
        pil_img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

    # Convert to RGB if necessary (handle RGBA, grayscale, etc.)
    if pil_img.mode not in ("RGB", "L"):
        pil_img = pil_img.convert("RGB")

    # Convert to base64
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=95)
    base64_str = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{base64_str}"


def create_classification_messages(
    image: Union[Image.Image, Dict[str, Any]],
    prompt: str,
    max_size: Optional[int] = None,
) -> List[Dict]:
    """Create chat messages for VLM classification."""
    image_uri = image_to_data_uri(image, max_size=max_size)

    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_uri}},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def classify_messages(
    llm: "LLM", sampling_params: "SamplingParams", messages: List[List[Dict]]
) -> List[Optional[str]]:
    """Run one vLLM chat call; return one label per message (None for an empty output)."""
    outputs = llm.chat(
        messages=messages,
        sampling_params=sampling_params,
        use_tqdm=False,  # Already have outer progress bar
    )
    if len(outputs) != len(messages):
        raise RuntimeError(
            f"vLLM returned {len(outputs)} outputs for {len(messages)} prompts"
        )

    labels = []
    for output in outputs:
        text = output.outputs[0].text.strip() if output.outputs else ""
        labels.append(text or None)
    return labels


def is_input_error(error: Exception) -> bool:
    """True if one bad input caused the error, so retrying the other rows can help.

    vLLM 0.32 raises VLLMValidationError for a bad request (for example a prompt
    longer than --max-model-len); older vLLM and the multimodal processors raise
    ValueError. Anything else (a dead engine, CUDA out of memory, a broken output
    count) is not about one row and stops the run. The vLLM class is matched by
    name so the script does not depend on where vLLM defines it.
    """
    names = {cls.__name__ for cls in type(error).__mro__}
    return "VLLMValidationError" in names or isinstance(error, ValueError)


def classify_one_at_a_time(
    llm: "LLM",
    sampling_params: "SamplingParams",
    rows: List[int],
    messages: List[List[Dict]],
    errors: Dict[int, str],
) -> List[Optional[str]]:
    """Retry a failed batch row by row. Record each failing row in errors."""
    labels = []
    for idx, row_messages in zip(rows, messages):
        try:
            labels.extend(classify_messages(llm, sampling_params, [row_messages]))
        except Exception as e:
            if not is_input_error(e):
                raise
            errors[idx] = str(e)
            labels.append(None)
    return labels


def main(
    input_dataset: str,
    output_dataset: str,
    classes: str,
    prompt: Optional[str] = None,
    image_column: str = "image",
    model: str = "Qwen/Qwen2-VL-7B-Instruct",
    batch_size: int = 8,
    max_samples: Optional[int] = None,
    max_size: Optional[int] = None,
    gpu_memory_utilization: float = 0.9,
    max_model_len: Optional[int] = None,
    tensor_parallel_size: Optional[int] = None,
    split: str = "train",
    hf_token: Optional[str] = None,
    private: bool = False,
):
    """Classify images from a dataset using a Vision Language Model."""
    import torch
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    # Check GPU availability
    if not torch.cuda.is_available():
        logger.error("CUDA is not available. This script requires a GPU.")
        logger.error("If running locally, ensure you have a CUDA-capable GPU.")
        logger.error("For cloud execution, use: hf jobs uv run --flavor l40sx1 ...")
        sys.exit(1)

    # Parse classes
    class_list = [c.strip() for c in classes.split(",")]
    logger.info(f"Classes: {class_list}")

    # Create default prompt if not provided
    if prompt is None:
        prompt = f"Classify this image into one of the following categories: {', '.join(class_list)}"
    logger.info(f"Prompt template: {prompt}")

    # Login to HF if token provided
    HF_TOKEN = hf_token or os.environ.get("HF_TOKEN")
    if HF_TOKEN:
        login(token=HF_TOKEN)

    # Load dataset
    logger.info(f"Loading dataset: {input_dataset}")
    dataset = load_dataset(input_dataset, split=split)

    # Validate image column
    if image_column not in dataset.column_names:
        raise ValueError(
            f"Column '{image_column}' not found. Available: {dataset.column_names}"
        )

    # Limit samples if requested
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
        logger.info(f"Limited to {len(dataset)} samples")

    if len(dataset) == 0:
        logger.error(f"Split '{split}' of {input_dataset} has no rows to classify.")
        sys.exit(1)

    # Log resizing configuration
    if max_size:
        logger.info(f"Image resizing enabled: max dimension = {max_size}px")

    # Auto-detect tensor parallel size if not specified
    if tensor_parallel_size is None:
        tensor_parallel_size = torch.cuda.device_count()
        logger.info(f"Auto-detected {tensor_parallel_size} GPUs for tensor parallelism")

    # Initialize vLLM
    logger.info(f"Loading model: {model}")
    llm_kwargs = {
        "model": model,
        "gpu_memory_utilization": gpu_memory_utilization,
        "tensor_parallel_size": tensor_parallel_size,
        "trust_remote_code": True,  # Required for some VLMs
    }

    if max_model_len:
        llm_kwargs["max_model_len"] = max_model_len

    llm = LLM(**llm_kwargs)

    # Constrain output to one of the class labels (vLLM structured outputs).
    # StructuredOutputsParams + structured_outputs= is the API from vLLM 0.11.0+;
    # the old GuidedDecodingParams/guided_decoding= was removed in 0.12.0.
    structured = StructuredOutputsParams(choice=class_list)
    sampling_params = SamplingParams(
        temperature=0.1,  # Low temperature for consistent classification
        max_tokens=50,  # Classifications are short
        structured_outputs=structured,
    )

    # Process images in batches to avoid memory issues.
    # labels[i] is the label for dataset row i; rows that fail keep None and get an
    # entry in errors, so a failure can never shift labels onto other rows.
    logger.info(f"Processing {len(dataset)} images in batches of {batch_size}")

    labels: List[Optional[str]] = [None] * len(dataset)
    errors: Dict[int, str] = {}

    for batch_indices in tqdm(
        partition_all(batch_size, range(len(dataset))),
        total=(len(dataset) + batch_size - 1) // batch_size,
        desc="Classifying images",
    ):
        # Load and encode only this batch's images. A row that cannot be loaded
        # is recorded as failed and left out of the batch.
        batch_rows = []
        batch_messages = []
        for idx in batch_indices:
            try:
                image = dataset[idx][image_column]
                batch_messages.append(
                    create_classification_messages(image, prompt, max_size=max_size)
                )
                batch_rows.append(idx)
            except Exception as e:
                errors[idx] = f"could not load image: {e}"

        if not batch_rows:
            continue

        try:
            batch_labels = classify_messages(llm, sampling_params, batch_messages)
        except Exception as e:
            # Stop on engine or runtime failures (see is_input_error): retrying
            # them row by row would walk the rest of the dataset and push nulls.
            if not is_input_error(e):
                raise
            # One bad input (for example an image whose prompt is longer than
            # --max-model-len) fails the whole vLLM call, so retry the batch's
            # rows one at a time and lose only the rows that fail on their own.
            logger.warning(
                f"Batch failed ({str(e)[:200]}); retrying its {len(batch_rows)} images one at a time"
            )
            batch_labels = classify_one_at_a_time(
                llm, sampling_params, batch_rows, batch_messages, errors
            )

        for idx, label in zip(batch_rows, batch_labels):
            labels[idx] = label
            if label is None and idx not in errors:
                errors[idx] = "empty model output"

    # Report failures before pushing. If nothing was labelled, stop: an all-null
    # label column looks like a finished dataset but holds no results.
    labelled = sum(1 for label in labels if label is not None)
    if errors:
        all_failed = labelled == 0
        log = logger.error if all_failed else logger.warning
        if all_failed:
            log(f"All {len(dataset)} images failed, so nothing was pushed. First errors:")
        else:
            log(
                f"{len(errors)} of {len(dataset)} images have no label "
                "(null in the 'label' column). First errors:"
            )
        for idx, message in list(errors.items())[:3]:
            log(f"  row {idx}: {message[:300]}")
        if any("longer than the maximum model length" in m for m in errors.values()):
            log(
                "Some images need more tokens than --max-model-len allows: "
                "set --max-size (for example 768) or raise --max-model-len."
            )
    if labelled == 0:
        sys.exit(1)

    # Add classifications to dataset
    logger.info("Adding classifications to dataset...")
    dataset = dataset.add_column("label", labels)

    # Push to hub
    logger.info(f"Pushing to {output_dataset}...")
    dataset.push_to_hub(output_dataset, private=private, token=HF_TOKEN)

    # Print summary
    logger.info("Classification complete!")
    logger.info(f"Labelled {labelled} of {len(dataset)} images")
    logger.info(f"Output dataset: {output_dataset}")

    # Show distribution of classifications, including rows with no label
    label_counts = Counter(labels)
    logger.info("Classification distribution:")
    for label, count in sorted(label_counts.items(), key=lambda item: str(item[0])):
        percentage = (count / len(labels)) * 100 if labels else 0
        name = label if label is not None else "(no label)"
        logger.info(f"  {name}: {count} ({percentage:.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Classify images using Vision Language Models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Local GPU (Linux + CUDA): the header leaves vllm/torch/transformers to
    # the HF Jobs image, so add vllm with --with.
    # Basic classification
    uv run --with vllm vlm-classify.py \\
        username/input-dataset \\
        username/output-dataset \\
        --classes "document,photo,diagram,other"
    
    # With custom prompt
    uv run --with vllm vlm-classify.py \\
        username/input-dataset \\
        username/output-dataset \\
        --classes "index-card,manuscript,other" \\
        --prompt "What type of historical document is this?"
    
    # HF Jobs execution
    hf jobs uv run \\
        --flavor l40sx1 \\
        https://huggingface.co/datasets/uv-scripts/vllm/raw/main/vlm-classify.py \\
        username/input-dataset \\
        username/output-dataset \\
        --classes "title-page,content,index,other"
        """,
    )

    parser.add_argument(
        "input_dataset",
        help="Input dataset ID on Hugging Face Hub",
    )
    parser.add_argument(
        "output_dataset",
        help="Output dataset ID on Hugging Face Hub",
    )
    parser.add_argument(
        "--classes",
        required=True,
        help='Comma-separated list of classes (e.g., "cat,dog,other")',
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Custom classification prompt (default: auto-generated)",
    )
    parser.add_argument(
        "--image-column",
        default="image",
        help="Column name containing images (default: image)",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2-VL-7B-Instruct",
        help="Vision Language Model to use (default: Qwen/Qwen2-VL-7B-Instruct)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for inference (default: 8)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to process (for testing)",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=None,
        help="Maximum image dimension in pixels. Images larger than this will be resized while preserving aspect ratio (e.g., 768, 1024)",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="GPU memory utilization (default: 0.9)",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Maximum model context length",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=None,
        help="Number of GPUs for tensor parallelism (default: auto-detect)",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to use (default: train)",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="Hugging Face API token (or set HF_TOKEN env var)",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Make output dataset private",
    )

    args = parser.parse_args()

    # Show example command if no arguments
    if len(sys.argv) == 1:
        parser.print_help()
        print("\n" + "=" * 60)
        print("Example HF Jobs command:")
        print("=" * 60)
        print("""
hf jobs uv run \\
    --flavor l40sx1 \\
    -e HF_TOKEN=$(python3 -c "from huggingface_hub import get_token; print(get_token())") \\
    https://huggingface.co/datasets/uv-scripts/vllm/raw/main/vlm-classify.py \\
    davanstrien/sloane-index-cards \\
    username/classified-cards \\
    --classes "index-card,manuscript,title-page,other" \\
    --max-size 768 \\
    --max-samples 100
        """)
        sys.exit(0)

    main(
        input_dataset=args.input_dataset,
        output_dataset=args.output_dataset,
        classes=args.classes,
        prompt=args.prompt,
        image_column=args.image_column,
        model=args.model,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        max_size=args.max_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        split=args.split,
        hf_token=args.hf_token,
        private=args.private,
    )
