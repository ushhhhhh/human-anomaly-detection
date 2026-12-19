# Firearms and weapons: current limitation and planned enhancement

## Current status (what the application does today)

**The application does not detect firearms.** It does not report that a weapon or
firearm is present, and no part of the current result or decision logic depends on
weapon detection. The dashboard's Models & limits page lists "Firearm detection /
pointing a firearm" as *not supported*.

Videos with visible firearms can still produce a *potential anomaly* or *Normal*
result. That result says nothing about weapons.

## Why the current detector cannot see firearms

The people and object detector is torchvision Faster R-CNN (MobileNetV3-Large FPN)
trained on COCO 2017. COCO has 91 category IDs, of which 80 are used. Its object classes
include `knife`, `scissors`, `baseball bat`, `cell phone` and `remote`, but **no
firearm, gun, pistol or rifle class**.

A detector can only output labels it was trained to output. A handgun in the frame is
therefore either ignored or matched to a visually similar COCO class, which is not
reliable. Lowering the score threshold does not help, because the model has no
firearm class to score.

Test on the 11.4 s uploaded video (two people pointing pistols from about 2 s onward):
the detector reported only `person` boxes (0.68–1.00) in every sampled frame, and no
object at all. This is the expected result for a COCO model.

## Why an open-vocabulary detector could address it

An open-vocabulary detector (for example OWL-ViT, Google, Apache-2.0) is trained to
match free text to image regions. A prompt such as "a handgun" or "a pistol" can be
scored without a dedicated firearm class in the training labels.

This is a *different kind of model*, and it has different risks:

- It can fire on look-alikes: phones, remotes, tools, and torches.
- Its accuracy on small objects is unknown until measured.
- It can't tell a real firearm from a toy or a prop, so its output is always a
  *possible* weapon, never a confirmed one.

## Planned design (future enhancement, not implemented)

- Separate module `app/weapon.py`, with results under their own `weapon` key and
  their own card. The anomaly model, its thresholds, the camera warning, the gesture
  module and the decision engine stay unchanged.
- Run the detector on crops around each person's arms and hands taken from the
  full-resolution frame, at about 1 frame per second. Whole-frame resizing loses
  small guns.
- Accept a candidate only if it passes a fixed score threshold, is near a detected
  person, and appears in at least 3 sampled frames spanning at least 1 s.
- Warning wording: **"Possible weapon detected – Review required."** It must never say
  "firearm confirmed", and it must never describe a person as dangerous or criminal.
- Tests: missed detections, false candidates on phones, remotes, tools and cameras,
  the temporal rule, wording checks, and proof that the decision engine and anomaly
  thresholds are unchanged.

Threshold choice happens before any test result is seen. The evaluation needs
positive videos (firearms visible) and negative videos (phones, cameras, tools, and
other objects) that were not used to choose settings.

## Evaluation before integration (after the current presentation)

1. Freeze the settings from validation clips only.
2. Run the uploaded 11.4 s video as the positive case, with frame-level labels.
3. Run negative clips with phones, cameras and tools, and count false candidates.
4. Report misses, false candidates, speed on CPU and the number of positive videos.
   With only one positive video, no detection rate can be reported.

Integration into the application is considered only after this evaluation.

## Approved requirements for implementation (after the presentation)

Status: **approved in principle, not started.** No downloads, installs or code changes
have been made for this.

- Weapon detection is completely separate from the anomaly model. The original decision
  engine and anomaly thresholds are preserved.
- Analysis uses full-frame and person-region crops (arms and hands), taken from the
  full-resolution frame.
- Uncertain detections are kept visible, not silently discarded.
- The existing COCO detections are preserved, including the `baseball bat` prediction
  at 13.44 s in the second uploaded video (score 0.63). That prediction is most likely
  a long gun, and it stays in the results as a COCO prediction.
- Temporal persistence is not treated as proof of a real firearm.
- Thresholds are selected on positive and negative validation clips before the final test.
- No reliable detection rate is claimed from two positive videos.
- Analysis is capped at 60 seconds. Longer videos are reported as exceeding the cap,
  and only the first 60 seconds are analysed for weapons.
- All existing tests and the new tests must pass.

Inputs still needed: 5–10 negative clips with phones, cameras and tools (no weapons),
and, if available, one or two additional positive clips for validation.
