# AV Corner Scenarios

## 1. The "Occluded Unprotected Left" (Planning Failure)
**Scenario:** The AV is making an unprotected left turn at a green light. A large semi-truck in the opposing left-turn lane blocks the AV's view of the opposing straight lane. A speeding motorcycle is coming down that straight lane.
**Analysis:** Camera-only fails because it physically cannot see through the truck. Multi-modal fails because LiDAR also requires line-of-sight. The mitigation here isn't a better sensor, but a planning/behavioral fix (e.g., creeping forward slowly, or relying on V2X vehicle-to-everything communication).

## 2. The "Adversarial Object" (Perception Failure)
**Scenario:** A delivery truck is driving in front of the AV. The back of the truck has a massive photorealistic advertisement of a person stepping into the road.
**Analysis:** Camera-only will likely slam on the brakes (phantom braking) because it classifies the 2D image as a 3D pedestrian. Multi-modal will be safe because LiDAR and Radar will confirm the object is flat and moving at the same speed as the truck.

## 3. The "High Beam Blinding" (Sensor Failure)
**Scenario:** At night, an oncoming vehicle on a two-lane road has its high beam headlights on or specifically misaligned headlights pointing directly into the AV's cameras, causing severe glare and lens flare.
**Analysis:** Camera-only systems can be completely blinded (washed out) by intense direct light, losing the ability to see lane lines, pedestrians, or the oncoming car's exact boundaries, similar to a human driver. Multi-modal systems excel here: Radar easily tracks the oncoming vehicle regardless of glare, and LiDAR (operating on specific infrared wavelengths) is largely immune to visible light glare, allowing the AV to maintain a 3D understanding of the road and surrounding obstacles.

## 4. The "Conflicting Lane Lines" (Perception/Localization Failure)
**Scenario:** An active highway construction zone where old lane lines were improperly eradicated ("ghost lines") and crisscross with new temporary painted lines. The lanes may also unexpectedly shift towards concrete barriers.
**Analysis:** Camera-only systems rely heavily on visible lane lines for lane centering. When faced with crisscrossing ghost lines and temporary lines, the vision model can become easily confused, potentially causing the AV to suddenly veer out of its lane or into a barrier at highway speeds. Multi-modal systems (often paired with High-Definition maps) mitigate this by using LiDAR to actively track stationary infrastructure (like the concrete barriers, traffic cones, and road edges) to precisely localize the vehicle and maintain a safe path, relying on the 3D geometry of the road rather than just the 2D painted lines.


token:
<REDACTED_HF_TOKEN>