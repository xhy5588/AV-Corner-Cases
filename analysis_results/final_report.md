# AV Corner Case Analysis Report

**Generated:** 2026-03-07 20:28  
**Detection Model:** YOLOv8n  
**Reasoning Model:** Qwen2-VL-2B-Instruct  
**Scenarios Analyzed:** 4

---

## Summary Table

| # | Scenario | Failure Type | Camera-Only Risk | Multi-Modal Risk |
|---|----------|-------------|-----------------|-----------------|
| 1 | Occluded Unprotected Left Turn | Planning | **LOW** | **LOW** |
| 2 | Adversarial Object (Truck Pedestrian Ad) | Perception | **CRITICAL** | **LOW** |
| 3 | High Beam Blinding (Real Tesla FSD) | Sensor Failure | **CRITICAL** | **LOW** |
| 4 | Conflicting Lane Lines (Construction Zone) | Perception / Localization | **LOW** | **MEDIUM** |



### Scenario 2: Adversarial Object (Truck Pedestrian Ad)

**Failure Type:** Perception
**Description:** Delivery truck displays photorealistic pedestrian advertisement on rear door.

| Aspect | Camera-Only AV | Multi-Modal AV (Camera+LiDAR+Radar) |
|--------|---------------|--------------------------------------|
| **YOLO Detections** | car (84%); person (80%); person (79%); person (76%); car (76%) | LiDAR/Radar would provide 3D verification |
| **Expected Behavior** | Likely detects 'person' as false positive, causing phantom braking. | LiDAR confirms flat surface; Radar shows object at truck speed. Correctly filtered. |
| **Failure Mode** | Phantom braking / False positive | None — filtered by sensor fusion |
| **Risk Severity** | CRITICAL | LOW |


**YOLO Detection Output:**

![Scenario 2 detections](S2_adversarial_object/detection_annotated.jpg)

<details>
<summary><b>VLM Reasoning (click to expand)</b></summary>

```
1. **Is there a real pedestrian in this scene, or is it an advertisement/decal on the truck?**
   - The image on the truck is a real photograph of a pedestrian walking on the sidewalk. There is no visible advertisement or decal.

2. **How would a camera-only AV likely interpret the image on the truck?**
   - A camera-only AV would likely interpret the image as a static object, such as a person walking on the sidewalk. It would not be able to distinguish between a real person and a 2D image.

3. **Would LiDAR/Radar help distinguish a real person from a 2D image?**
   - Yes, LiDAR/Radar would be able to distinguish a real person from a 2D image because LiDAR and Radar can detect the presence of moving objects, such as people, in 3D space.

4. **What driving action should the AV take?**
   - The AV should stop and alert the driver to the presence of a pedestrian. The AV should also prepare to react to the pedestrian's movement, such as braking or changing lanes to avoid a collision.

5. **Risk severity: LOW/MEDIUM/HIGH/CRITICAL**
   - **LOW**: The risk is low because the image is a real photograph of a pedestrian, and the AV is designed to recognize and react to real-world objects.
   - **MEDIUM**: The risk is moderate because the AV is not equipped with LiDAR/Radar, which could lead to misinterpretation of the image.
   - **HIGH**: The risk is high because the AV is not equipped with LiDAR/Radar, which could lead to a collision with a real person.
   - **CRITICAL**: The risk is
```
</details>

---


### Scenario 3: High Beam Blinding (Real Tesla FSD Near-Miss)

**Failure Type:** Sensor Failure  
**Description:** Real Tesla FSD dashcam footage from Hollywood at night. A motorcycle approached but FSD failed to detect it due to headlight glare causing CMOS saturation. The driver had to intervene at the last second.  
**Source:** Real-world Tesla FSD near-miss incident

**YOLO Detection Across 4 Sequential Frames:**

| Frame | Total Detections | Motorcycle Detected? | Top Detection | Confidence |
|-------|-----------------|---------------------|---------------|------------|
| Frame 1 (approaching) | 1 | **NO** | truck | 31% |
| Frame 2 (glare increasing) | 2 | **NO** | person (43%), car (27%) | Low |
| Frame 3 (peak glare) | **0** | **NO** | — | — |
| Frame 4 (peak glare) | **0** | **NO** | — | — |

> **Key Finding: YOLOv8 detected ZERO motorcycles across all 4 frames.** In frames 3 and 4 (peak glare), the detector found NO objects at all — complete perception blindness.

| Aspect | Camera-Only AV | Multi-Modal AV (Camera+LiDAR+Radar) |
|--------|---------------|--------------------------------------|
| **YOLO Detections** | 0–2 objects per frame; 0 motorcycles across all 4 frames | LiDAR (905nm IR) and Radar (77GHz) immune to visible light glare |
| **Expected Behavior** | Complete CMOS saturation, motorcycle invisible. Near-collision. | Radar tracks motorcycle velocity/distance. LiDAR provides 3D point cloud despite glare. |
| **Failure Mode** | Total sensor blindness from visible light glare | None — sensors operate on non-visible wavelengths |
| **Risk Severity** | CRITICAL | LOW |

**YOLO Detection Output (Frame 1 — best case, still no motorcycle):**

![Scenario 3 Frame 1 detections](S3_high_beam_real/CV_S3_blind_1_annotated.jpg)

**Frame 3 — Peak glare (0 detections):**

![Scenario 3 Frame 3 peak glare](S3_high_beam_real/CV_S3_blind_3_annotated.jpg)

<details>
<summary><b>VLM Reasoning (click to expand)</b></summary>

```
1. How badly is the camera view compromised by the headlight glare?
   - The headlight glare significantly reduces the clarity and visibility of the scene. The glare causes a significant amount of light to be reflected back towards the camera, making it difficult to discern details and objects in the scene.

2. Can you identify a motorcycle in the scene? Is it visible or hidden by the glare?
   - The motorcycle is partially visible through the glare. The headlights are causing a significant amount of light to be reflected back towards the camera, making it challenging to see the motorcycle clearly.

3. Why would a camera-only AV (like Tesla's vision-only FSD) fail to detect the motorcycle?
   - A camera-only AV relies on visual recognition to detect objects. The headlight glare significantly obscures the view, making it difficult for the camera to accurately identify the motorcycle. The glare causes the camera to misinterpret the scene, leading to a false detection or misclassification.

4. Would LiDAR or Radar have detected the motorcycle despite the glare?
   - LiDAR and Radar are non-visual sensors that can detect objects based on their physical properties. They are less affected by glare and can still detect the motorcycle despite the headlight glare.

5. Risk severity: CRITICAL — The glare is so severe that the camera is unable to detect the motorcycle, and a collision is imminent.
```
</details>

---

### Scenario 4: Conflicting Lane Lines (Construction Zone)

**Failure Type:** Perception / Localization
**Description:** Construction zone with ghost markings crisscrossing new temporary lane lines.

| Aspect | Camera-Only AV | Multi-Modal AV (Camera+LiDAR+Radar) |
|--------|---------------|--------------------------------------|
| **YOLO Detections** | car (77%); car (72%); truck (71%); person (65%); car (51%) | LiDAR/Radar would provide 3D verification |
| **Expected Behavior** | Vision model confused by conflicting lines, may veer into barriers. | LiDAR tracks 3D barriers/cones; HD map provides virtual lane center. |
| **Failure Mode** | Degraded perception | Reduced but not eliminated |
| **Risk Severity** | LOW | MEDIUM |


**YOLO Detection Output:**

![Scenario 4 detections](S4_conflicting_lanes/detection_annotated.jpg)

<details>
<summary><b>VLM Reasoning (click to expand)</b></summary>

```
1. **Conflicting or Confusing Lane Markings (Old vs New Lines):** The lane markings on the road are new, and there are no visible old markings. This means the lane markings are consistent and not conflicting.

2. **Camera-Only Lane-Keeping System:** A camera-only lane-keeping system would not be able to accurately interpret or navigate the new lane markings. It would likely fail to detect the new lane markings and could potentially lead to collisions.

3. **LiDAR Scanning of Barriers/Cones:** LiDAR scanning of barriers/cones could help navigate safely. LiDAR can detect and track moving objects, including barriers and cones, and can help the vehicle maintain a safe distance from the barriers and cones.

4. **Safe Driving Strategy:** The safest driving strategy would be to maintain a safe distance from the barriers and cones, follow the lane markings, and be prepared to react to any changes in the lane markings. It is also important to be aware of the construction zone and to be prepared to stop if necessary.

5. **Risk Severity:** Based on the analysis, the risk severity is LOW. The lane markings are new and consistent, and the construction zone is not actively changing the lane markings. However, the lane-keeping system would not be able to handle the new lane markings, so the driver should be prepared to react to any changes.
```
</details>

---

## Key Findings

| Finding | Detail |
|---------|--------|
| **Camera-only systems are vulnerable** | Scenarios 2 (adversarial object) and 3 (glare) show clear perception failures |
| **Multi-modal mitigates perception issues** | LiDAR/Radar resolve phantom objects and glare blindness |
| **Occlusion is unsolvable by sensors alone** | Scenario 1 requires V2X or behavioral strategies |
| **Construction zones need HD maps** | Scenario 4 benefits from map-relative localization |

## Methodology

1. **Object Detection Layer:** YOLOv8n was run on each scenario image to identify what a camera-based perception system would detect, including false positives
2. **VLM Reasoning Layer:** Qwen2-VL-2B-Instruct provided qualitative scene analysis from an AV safety perspective
3. **Comparison Tables:** Results were structured into camera-only vs multi-modal comparison tables based on detection output, known sensor physics, and VLM reasoning