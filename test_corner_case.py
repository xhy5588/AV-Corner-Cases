"""
Corner Case Analyzer for Autonomous Vehicles
=============================================
Uses Qwen2-VL-2B-Instruct to analyze driving images for corner-case
hazards from both camera-only and multi-modal AV perspectives.

Usage:
    python test_corner_case.py <image_path>
    python test_corner_case.py <image_dir>           # batch mode
    python test_corner_case.py <image_path> --prompt "custom prompt"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor


# ---------------------------------------------------------------------------
# Prompts tuned for AV corner-case analysis
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an autonomous vehicle safety engineer analyzing driving scenes "
    "for potential corner cases that could challenge self-driving systems."
)

DEFAULT_ANALYSIS_PROMPT = """\
Analyze this driving scene image as an AV safety engineer. Provide a structured analysis:

1. **Scene Description**: Briefly describe what is in the image.

2. **Corner Case Identification**: Identify any elements that could confuse an autonomous vehicle's perception system. Examples include:
   - Advertisements or decals depicting people, vehicles, or road features
   - Unusual lighting (glare, shadows creating false lane lines)
   - Ambiguous road markings or signage
   - Occluded objects or unusual object placements
   - Weather-related visual artifacts

3. **Camera-Only AV Analysis**: How would a camera-only autonomous vehicle (like Tesla's vision-only system) likely interpret this scene? What mistakes might it make?

4. **Multi-Modal AV Analysis**: How would an AV with cameras + LiDAR + radar handle this same scene? Would the additional sensors help resolve the ambiguity?

5. **Risk Assessment**:
   - Severity: [LOW / MEDIUM / HIGH / CRITICAL]
   - Likelihood of misperception: [LOW / MEDIUM / HIGH]
   - Recommended action: What should the AV do?

6. **Summary**: One-sentence summary of the corner case.
"""


def load_model(device: str = "cuda"):
    """Load Qwen2-VL-2B-Instruct (fits comfortably on 12 GB VRAM)."""
    model_id = "Qwen/Qwen2-VL-2B-Instruct"
    print(f"Loading {model_id} ...")

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_id)
    print("Model loaded successfully.\n")
    return model, processor


def analyze_image(
    image_path: str,
    model,
    processor,
    prompt: str = DEFAULT_ANALYSIS_PROMPT,
    max_tokens: int = 1024,
) -> dict:
    """Run a single image through the VLM and return structured results."""
    print(f"Analyzing: {image_path}")
    start = time.time()

    image = Image.open(image_path).convert("RGB")

    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        },
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text], images=[image], padding=True, return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_tokens)

    generated_ids_trimmed = [
        out[len(inp) :] for inp, out in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    elapsed = time.time() - start

    return {
        "image": os.path.basename(image_path),
        "image_path": str(image_path),
        "analysis": output_text,
        "inference_time_s": round(elapsed, 2),
        "timestamp": datetime.now().isoformat(),
    }


def collect_images(path: str) -> list[str]:
    """Return a list of image paths from a file or directory."""
    p = Path(path)
    if p.is_file():
        return [str(p)]
    if p.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        return sorted(str(f) for f in p.iterdir() if f.suffix.lower() in exts)
    print(f"Error: {path} is not a valid file or directory.")
    sys.exit(1)


def print_result(result: dict):
    """Pretty-print a single analysis result."""
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  IMAGE: {result['image']}")
    print(f"  TIME:  {result['inference_time_s']}s")
    print(sep)
    print(result["analysis"])
    print(sep + "\n")


def save_results(results: list[dict], output_dir: str):
    """Persist results to JSON and human-readable text."""
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = os.path.join(output_dir, f"corner_case_report_{ts}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    txt_path = os.path.join(output_dir, f"corner_case_report_{ts}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Corner Case Analysis Report — {ts}\n")
        f.write(f"Model: Qwen2-VL-2B-Instruct\n")
        f.write(f"Images analyzed: {len(results)}\n\n")
        for r in results:
            f.write(f"{'='*60}\n")
            f.write(f"Image: {r['image']}\n")
            f.write(f"Path:  {r['image_path']}\n")
            f.write(f"Time:  {r['inference_time_s']}s\n")
            f.write(f"{'='*60}\n")
            f.write(r["analysis"] + "\n\n")

    print(f"Results saved to:\n  {json_path}\n  {txt_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Analyze driving images for AV corner cases"
    )
    parser.add_argument(
        "input",
        help="Path to a single image or a directory of images",
    )
    parser.add_argument(
        "--prompt", "-p",
        default=DEFAULT_ANALYSIS_PROMPT,
        help="Custom analysis prompt (default: structured AV corner-case prompt)",
    )
    parser.add_argument(
        "--max-tokens", "-t",
        type=int,
        default=1024,
        help="Maximum tokens to generate (default: 1024)",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default=None,
        help="Directory to save reports (default: <input_dir>/results)",
    )
    args = parser.parse_args()

    # Resolve output directory
    inp = Path(args.input)
    if args.output_dir:
        output_dir = args.output_dir
    elif inp.is_dir():
        output_dir = str(inp / "results")
    else:
        output_dir = str(inp.parent / "results")

    images = collect_images(args.input)
    if not images:
        print("No images found.")
        sys.exit(1)

    print(f"Found {len(images)} image(s) to analyze.\n")

    model, processor = load_model()

    results = []
    for img_path in images:
        result = analyze_image(
            img_path, model, processor,
            prompt=args.prompt, max_tokens=args.max_tokens,
        )
        print_result(result)
        results.append(result)

    save_results(results, output_dir)

    print("\nDone! Analyzed %d image(s)." % len(results))


if __name__ == "__main__":
    main()
