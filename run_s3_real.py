"""Run YOLO + VLM analysis on the 4 real Tesla FSD blind-light frames."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path

import torch
from PIL import Image
from ultralytics import YOLO
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

OUT_DIR = r"d:\CV_Final\analysis_results\S3_high_beam_real"
os.makedirs(OUT_DIR, exist_ok=True)

IMAGES = [
    r"d:\CV_Final\test_img\CV_S3_blind_1.png",
    r"d:\CV_Final\test_img\CV_S3_blind_2.png",
    r"d:\CV_Final\test_img\CV_S3_blind_3.jpg",
    r"d:\CV_Final\test_img\CV_S3_blind_4.jpg",
]

# ---- Layer 1: YOLO on all 4 frames ----
print("=" * 60)
print("  YOLO Detection on 4 FSD Blind-Light Frames")
print("=" * 60)

model = YOLO("yolov8n.pt")
all_results = []

for img_path in IMAGES:
    fname = os.path.basename(img_path)
    print(f"\n[YOLO] {fname}")
    results = model(img_path, verbose=False)
    result = results[0]

    # Save annotated
    annotated = result.plot()[:, :, ::-1]
    ann_name = Path(fname).stem + "_annotated.jpg"
    ann_path = os.path.join(OUT_DIR, ann_name)
    Image.fromarray(annotated).save(ann_path, quality=95)

    # Parse
    dets = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls_id]
        dets.append({"class": label, "confidence": round(conf, 3)})

    dets.sort(key=lambda d: -d["confidence"])
    classes = {}
    for d in dets:
        classes[d["class"]] = classes.get(d["class"], 0) + 1
    summary = ", ".join(f"{v}x {k}" for k, v in sorted(classes.items()))
    print(f"  Detected {len(dets)} objects: {summary or 'NONE'}")

    # Check for motorcycle
    has_motorcycle = any(d["class"] == "motorcycle" for d in dets)
    print(f"  Motorcycle detected: {'YES' if has_motorcycle else 'NO'}")

    frame_data = {
        "image": fname,
        "total_detections": len(dets),
        "detections": dets,
        "has_motorcycle": has_motorcycle,
        "annotated_image": ann_path,
    }
    all_results.append(frame_data)

# Save combined JSON
with open(os.path.join(OUT_DIR, "all_detections.json"), "w") as f:
    json.dump(all_results, f, indent=2)

# ---- Summary table ----
print("\n" + "=" * 60)
print("  YOLO DETECTION SUMMARY")
print("=" * 60)
print(f"{'Frame':<25} {'Objects':<5} {'Motorcycle?':<12} {'Top Detections'}")
print("-" * 80)
for r in all_results:
    top = "; ".join(f"{d['class']}({d['confidence']:.0%})" for d in r["detections"][:3])
    print(f"{r['image']:<25} {r['total_detections']:<5} {'YES' if r['has_motorcycle'] else 'NO':<12} {top or 'NONE'}")

# ---- Layer 2: VLM on the worst frame (frame 1 — max glare) ----
print("\n" + "=" * 60)
print("  VLM Reasoning on worst glare frame")
print("=" * 60)

vlm_prompt = (
    "This is a real Tesla FSD (Full Self-Driving) dashcam image from Hollywood at night. "
    "A motorcycle was approaching but FSD almost hit it because the headlights caused severe glare. Analyze:\n"
    "1. How badly is the camera view compromised by the headlight glare?\n"
    "2. Can you identify a motorcycle in the scene? Is it visible or hidden by the glare?\n"
    "3. Why would a camera-only AV (like Tesla's vision-only FSD) fail to detect the motorcycle?\n"
    "4. Would LiDAR or Radar have detected the motorcycle despite the glare?\n"
    "5. Risk severity: LOW/MEDIUM/HIGH/CRITICAL"
)

model_id = "Qwen/Qwen2-VL-2B-Instruct"
print(f"Loading {model_id}...")
vlm_model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_id, torch_dtype=torch.float16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_id)

# Use frame 1 (most intense glare)
vlm_image = Image.open(IMAGES[0]).convert("RGB")
messages = [
    {"role": "system", "content": [{"type": "text", "text":
        "You are an autonomous vehicle safety engineer analyzing a real-world near-miss incident."}]},
    {"role": "user", "content": [
        {"type": "image", "image": vlm_image},
        {"type": "text", "text": vlm_prompt},
    ]},
]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[vlm_image], padding=True, return_tensors="pt").to(vlm_model.device)

with torch.no_grad():
    gen_ids = vlm_model.generate(**inputs, max_new_tokens=768)
trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen_ids)]
output = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

with open(os.path.join(OUT_DIR, "vlm_reasoning.txt"), "w", encoding="utf-8") as f:
    f.write(output)

print("\nVLM Output:")
print(output)
print("\n" + "=" * 60)
print(f"  All results saved to: {OUT_DIR}")
print("=" * 60)
