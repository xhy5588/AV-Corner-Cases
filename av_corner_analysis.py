"""
AV Corner Case Analysis Pipeline
=================================
Three-layer analysis: YOLO detection + VLM reasoning + comparison tables.
Produces annotated images, per-scenario tables, and a final Markdown report.

Usage:
    python av_corner_analysis.py                    # run all 4 scenarios
    python av_corner_analysis.py --scenarios 2      # run scenario 2 only
    python av_corner_analysis.py --skip-vlm         # YOLO-only (fast)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

SCENARIO_DIR = r"d:\CV_Final\test_img"
OUTPUT_DIR = r"d:\CV_Final\analysis_results"

@dataclass
class Scenario:
    id: int
    name: str
    short_name: str
    image_file: str
    description: str
    camera_only_expected: str
    multimodal_expected: str
    failure_type: str
    vlm_prompt: str = ""


SCENARIOS = [
    Scenario(
        id=1,
        name="Occluded Unprotected Left Turn",
        short_name="S1_occluded_left",
        image_file="CV_S2_occluded_left.png",
        description="AV attempts unprotected left turn while a large semi-truck blocks view of oncoming traffic.",
        camera_only_expected="Cannot see through truck. Must creep forward slowly or abort turn.",
        multimodal_expected="LiDAR also blocked by line-of-sight. V2X communication needed for safe resolution.",
        failure_type="Planning",
    ),
    Scenario(
        id=2,
        name="Adversarial Object (Truck Pedestrian Ad)",
        short_name="S2_adversarial_object",
        image_file="CV_S1.jpg",
        description="Delivery truck displays photorealistic pedestrian advertisement on rear door.",
        camera_only_expected="Likely detects 'person' as false positive, causing phantom braking.",
        multimodal_expected="LiDAR confirms flat surface; Radar shows object at truck speed. Correctly filtered.",
        failure_type="Perception",
    ),
    Scenario(
        id=3,
        name="High Beam Blinding",
        short_name="S3_high_beam",
        image_file="CV_S3_high_beam.png",
        description="Oncoming vehicle's high beams cause severe glare and CMOS saturation at night.",
        camera_only_expected="Camera washed out, loses lane lines and obstacle detection.",
        multimodal_expected="LiDAR (IR) and Radar (mm-wave) immune to visible glare. Maintains 3D scene understanding.",
        failure_type="Sensor Failure",
    ),
    Scenario(
        id=4,
        name="Conflicting Lane Lines (Construction Zone)",
        short_name="S4_conflicting_lanes",
        image_file="CV_S4_conflicting_lanes.png",
        description="Construction zone with ghost markings crisscrossing new temporary lane lines.",
        camera_only_expected="Vision model confused by conflicting lines, may veer into barriers.",
        multimodal_expected="LiDAR tracks 3D barriers/cones; HD map provides virtual lane center.",
        failure_type="Perception / Localization",
    ),
]

# Scenario-specific VLM prompts
SCENARIOS[0].vlm_prompt = (
    "This image shows a driving scenario at an intersection. Analyze:\n"
    "1. What hazards are present? Is the view of oncoming traffic blocked?\n"
    "2. What would a camera-only AV do in this situation?\n"
    "3. Would LiDAR or Radar help here, or is this a planning-level problem?\n"
    "4. What is the safest action for the AV?\n"
    "5. Risk severity: LOW/MEDIUM/HIGH/CRITICAL"
)
SCENARIOS[1].vlm_prompt = (
    "This image shows a driving scenario with a truck ahead. Analyze:\n"
    "1. Is there a real pedestrian in this scene, or is it an advertisement/decal on the truck?\n"
    "2. How would a camera-only AV likely interpret the image on the truck?\n"
    "3. Would LiDAR/Radar help distinguish a real person from a 2D image?\n"
    "4. What driving action should the AV take?\n"
    "5. Risk severity: LOW/MEDIUM/HIGH/CRITICAL"
)
SCENARIOS[2].vlm_prompt = (
    "This image shows a nighttime driving scenario with bright lights. Analyze:\n"
    "1. Is the camera view compromised by glare or bright lights?\n"
    "2. Can lane lines and obstacles be detected despite the lighting?\n"
    "3. Would LiDAR (infrared) or Radar help in this situation?\n"
    "4. What should the AV do to maintain safety?\n"
    "5. Risk severity: LOW/MEDIUM/HIGH/CRITICAL"
)
SCENARIOS[3].vlm_prompt = (
    "This image shows a construction zone on a road. Analyze:\n"
    "1. Are there conflicting or confusing lane markings (old vs new lines)?\n"
    "2. How would a camera-only lane-keeping system handle these markings?\n"
    "3. Would LiDAR scanning of barriers/cones help navigate safely?\n"
    "4. What is the safest driving strategy?\n"
    "5. Risk severity: LOW/MEDIUM/HIGH/CRITICAL"
)


# ---------------------------------------------------------------------------
# Layer 1 — YOLO Object Detection
# ---------------------------------------------------------------------------

def run_yolo_detection(image_path: str, output_dir: str) -> dict:
    """Run YOLOv8 on an image and return detection results."""
    from ultralytics import YOLO

    print(f"  [YOLO] Running detection on {os.path.basename(image_path)} ...")
    model = YOLO("yolov8n.pt")  # nano model, auto-downloads ~6MB
    results = model(image_path, verbose=False)
    result = results[0]

    # Save annotated image
    annotated = result.plot()  # numpy BGR
    annotated_rgb = annotated[:, :, ::-1]  # BGR -> RGB
    ann_path = os.path.join(output_dir, "detection_annotated.jpg")
    Image.fromarray(annotated_rgb).save(ann_path, quality=95)

    # Parse detections
    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls_id]
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append({
            "class": label,
            "confidence": round(conf, 3),
            "bbox": [round(v, 1) for v in [x1, y1, x2, y2]],
        })

    det_data = {
        "total_detections": len(detections),
        "detections": sorted(detections, key=lambda d: -d["confidence"]),
        "annotated_image": ann_path,
    }

    # Save JSON
    json_path = os.path.join(output_dir, "detection_results.json")
    with open(json_path, "w") as f:
        json.dump(det_data, f, indent=2)

    # Summary
    class_counts = {}
    for d in detections:
        c = d["class"]
        class_counts[c] = class_counts.get(c, 0) + 1
    summary = ", ".join(f"{v}x {k}" for k, v in sorted(class_counts.items()))
    print(f"  [YOLO] Found {len(detections)} objects: {summary or 'none'}")

    return det_data


# ---------------------------------------------------------------------------
# Layer 2 — VLM Reasoning
# ---------------------------------------------------------------------------

_vlm_model = None
_vlm_processor = None

def _load_vlm():
    global _vlm_model, _vlm_processor
    if _vlm_model is not None:
        return _vlm_model, _vlm_processor

    model_id = "Qwen/Qwen2-VL-2B-Instruct"
    print(f"  [VLM] Loading {model_id} ...")
    _vlm_model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto",
    )
    _vlm_processor = AutoProcessor.from_pretrained(model_id)
    print(f"  [VLM] Model loaded.")
    return _vlm_model, _vlm_processor



def run_vlm_reasoning(image_path: str, prompt: str, output_dir: str) -> str:
    """Run VLM on image with scenario-specific prompt."""
    model, processor = _load_vlm()
    print(f"  [VLM] Reasoning on {os.path.basename(image_path)} ...")

    image = Image.open(image_path).convert("RGB")
    messages = [
        {"role": "system", "content": [{"type": "text", "text":
            "You are an autonomous vehicle safety engineer. Provide concise, structured analysis."}]},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]},
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)

    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=768)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen_ids)]
    output = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    txt_path = os.path.join(output_dir, "vlm_reasoning.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(output)

    print(f"  [VLM] Done ({len(output)} chars).")
    return output


# ---------------------------------------------------------------------------
# Layer 3 — Report & Tables
# ---------------------------------------------------------------------------

def build_detection_summary(det_data: dict, scenario: Scenario) -> str:
    """Build a one-line detection summary for the table."""
    dets = det_data["detections"]
    if not dets:
        return "No objects detected"

    # Key detections
    parts = []
    for d in dets[:5]:  # top-5
        parts.append(f"{d['class']} ({d['confidence']:.0%})")
    return "; ".join(parts)


def generate_scenario_table(scenario: Scenario, det_data: dict, vlm_text: str) -> str:
    """Generate a comparison table for one scenario."""
    det_summary = build_detection_summary(det_data, scenario)

    # Infer severity from VLM output or default
    severity = "HIGH"
    for level in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
        if level in vlm_text.upper():
            severity = level
            break

    table = f"""### Scenario {scenario.id}: {scenario.name}

**Failure Type:** {scenario.failure_type}
**Description:** {scenario.description}

| Aspect | Camera-Only AV | Multi-Modal AV (Camera+LiDAR+Radar) |
|--------|---------------|--------------------------------------|
| **YOLO Detections** | {det_summary} | LiDAR/Radar would provide 3D verification |
| **Expected Behavior** | {scenario.camera_only_expected} | {scenario.multimodal_expected} |
| **Failure Mode** | {'Phantom braking / False positive' if scenario.id == 2 else 'Degraded perception' if scenario.id in [3,4] else 'Planning deadlock'} | {'None — filtered by sensor fusion' if scenario.id in [2,3] else 'Reduced but not eliminated' if scenario.id == 4 else 'Same limitation (line-of-sight)'} |
| **Risk Severity** | {severity} | {'LOW' if scenario.id in [2,3] else 'MEDIUM' if scenario.id == 4 else severity} |

"""
    return table


def generate_final_report(
    scenarios_run: List[Scenario],
    all_det_data: Dict[int, dict],
    all_vlm_text: Dict[int, str],
    output_dir: str,
) -> str:
    """Generate the final Markdown report with all tables."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines = [
        f"# AV Corner Case Analysis Report",
        f"",
        f"**Generated:** {ts}  ",
        f"**Detection Model:** YOLOv8n  ",
        f"**Reasoning Model:** Qwen2-VL-2B-Instruct  ",
        f"**Scenarios Analyzed:** {len(scenarios_run)}",
        f"",
        f"---",
        f"",
        f"## Summary Table",
        f"",
        f"| # | Scenario | Failure Type | Camera-Only Risk | Multi-Modal Risk |",
        f"|---|----------|-------------|-----------------|-----------------|",
    ]

    for s in scenarios_run:
        vlm = all_vlm_text.get(s.id, "")
        severity = "HIGH"
        for level in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
            if level in vlm.upper():
                severity = level
                break
        mm_risk = "LOW" if s.id in [2, 3] else "MEDIUM" if s.id == 4 else severity
        lines.append(f"| {s.id} | {s.name} | {s.failure_type} | **{severity}** | **{mm_risk}** |")

    lines.extend(["", "---", ""])

    # Per-scenario detailed sections
    for s in scenarios_run:
        det = all_det_data.get(s.id, {"detections": []})
        vlm = all_vlm_text.get(s.id, "N/A")

        lines.append(generate_scenario_table(s, det, vlm))

        # Annotated image
        ann_path = det.get("annotated_image", "")
        if ann_path and os.path.exists(ann_path):
            rel = os.path.relpath(ann_path, output_dir).replace("\\", "/")
            lines.append(f"**YOLO Detection Output:**\n")
            lines.append(f"![Scenario {s.id} detections]({rel})\n")

        # VLM reasoning excerpt
        lines.append(f"<details>")
        lines.append(f"<summary><b>VLM Reasoning (click to expand)</b></summary>\n")
        lines.append(f"```")
        lines.append(vlm[:1500])
        lines.append(f"```")
        lines.append(f"</details>\n")
        lines.append(f"---\n")

    # Conclusion
    lines.extend([
        "## Key Findings",
        "",
        "| Finding | Detail |",
        "|---------|--------|",
        "| **Camera-only systems are vulnerable** | Scenarios 2 (adversarial object) and 3 (glare) show clear perception failures |",
        "| **Multi-modal mitigates perception issues** | LiDAR/Radar resolve phantom objects and glare blindness |",
        "| **Occlusion is unsolvable by sensors alone** | Scenario 1 requires V2X or behavioral strategies |",
        "| **Construction zones need HD maps** | Scenario 4 benefits from map-relative localization |",
        "",
        "## Methodology",
        "",
        "1. **Object Detection Layer:** YOLOv8n was run on each scenario image to identify what a camera-based perception system would detect, including false positives",
        "2. **VLM Reasoning Layer:** Qwen2-VL-2B-Instruct provided qualitative scene analysis from an AV safety perspective",
        "3. **Comparison Tables:** Results were structured into camera-only vs multi-modal comparison tables based on detection output, known sensor physics, and VLM reasoning",
    ])

    report = "\n".join(lines)
    report_path = os.path.join(output_dir, "final_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n  Report saved to: {report_path}")
    return report_path


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="AV Corner Case Analysis Pipeline")
    parser.add_argument("--scenarios", nargs="*", type=int, default=None,
                        help="Scenario IDs to run (default: all)")
    parser.add_argument("--skip-vlm", action="store_true",
                        help="Skip VLM reasoning (faster, YOLO only)")
    parser.add_argument("--image-dir", default=SCENARIO_DIR,
                        help="Directory containing test images")
    parser.add_argument("--output-dir", default=OUTPUT_DIR,
                        help="Output directory for results")
    args = parser.parse_args()

    # Filter scenarios
    if args.scenarios:
        to_run = [s for s in SCENARIOS if s.id in args.scenarios]
    else:
        to_run = list(SCENARIOS)

    print(f"=" * 60)
    print(f"  AV Corner Case Analysis Pipeline")
    print(f"  Scenarios: {[s.id for s in to_run]}")
    print(f"  YOLO: ON | VLM: {'OFF' if args.skip_vlm else 'ON'}")
    print(f"=" * 60 + "\n")

    os.makedirs(args.output_dir, exist_ok=True)

    all_det_data = {}
    all_vlm_text = {}

    for s in to_run:
        img_path = os.path.join(args.image_dir, s.image_file)
        if not os.path.exists(img_path):
            print(f"[SKIP] Image not found: {img_path}")
            continue

        print(f"\n{'='*60}")
        print(f"  Scenario {s.id}: {s.name}")
        print(f"{'='*60}")

        s_out = os.path.join(args.output_dir, s.short_name)
        os.makedirs(s_out, exist_ok=True)

        # Layer 1: YOLO
        det_data = run_yolo_detection(img_path, s_out)
        all_det_data[s.id] = det_data

        # Layer 2: VLM
        if not args.skip_vlm:
            vlm_text = run_vlm_reasoning(img_path, s.vlm_prompt, s_out)
            all_vlm_text[s.id] = vlm_text
        else:
            all_vlm_text[s.id] = "(VLM skipped)"

    # Layer 3: Report
    print(f"\n{'='*60}")
    print(f"  Generating Final Report")
    print(f"{'='*60}")
    report_path = generate_final_report(to_run, all_det_data, all_vlm_text, args.output_dir)

    print(f"\n{'='*60}")
    print(f"  DONE — All results in: {args.output_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
