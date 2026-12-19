# Exploratory motion-pattern analysis: findings and limits

**Status:** exploratory, unvalidated. It does not detect fights, aggression, violence, shouting or facial expressions.
It is separate from the general anomaly detector, the fight classifier work and Objectives 1-3.

## What it measures

Per 1-second window, from dense optical flow (Farneback) at about 5 samples per second, scaled to 320 px wide:

- `mean_motion`: average flow magnitude.
- `sudden_change`: largest frame-to-frame change in motion within the window.
- `regions`: number of separate moving blobs above a minimum size.
- `camera_shift`: median flow, a proxy for camera movement.

A clip-level `repeat` value (autocorrelation of motion energy at 0.3-2 s lags) is descriptive only and is not used for flags.

A window is flagged only if one of `mean_motion`, `sudden_change` or `regions` has a robust z-score of at least 3.5 within its own clip, and the window is not camera motion. Outcomes:

- `POTENTIAL ANOMALY DETECTED - REVIEW REQUIRED`: at least one flagged window.
- `INSUFFICIENT EVIDENCE`: camera motion in more than 30% of windows, fewer than 4 windows, or almost no visible motion.
- `ORDINARY MOTION`: no window stood out.

## What it does not measure

- Facial expressions (no face model is used).
- Shouting or any audio.
- Physical contact (overlapping blobs are not treated as contact).

## Results on the 9 local clips (not validated; no labels)

| Clip (folder) | Outcome | Notes |
|---|---|---|
| fights: martial-arts sparring | INSUFFICIENT EVIDENCE | camera motion in 100% of windows |
| fights: boxing on pads | INSUFFICIENT EVIDENCE | camera motion in 77% of windows |
| fights: man grimacing | POTENTIAL ANOMALY | 2 events, 11-13 s and 15-16 s. Frames checked: head turns and expression changes, no contact |
| fights: sofa argument | POTENTIAL ANOMALY | 1 event, 11-12 s. Frames checked: hand gestures and a forward lean during an argument, no contact |
| fights: woman shouting | ORDINARY MOTION | no window stood out |
| fights: man pulling faces | POTENTIAL ANOMALY | 4 events. Frames checked for 0-2 s and 5-7 s: head and arm movement. 10-11 s and 17-18 s not checked |
| fights: gym boxing (WhatsApp) | INSUFFICIENT EVIDENCE | camera motion in 85% of windows |
| walking | INSUFFICIENT EVIDENCE | camera motion in 78% of windows. Rechecked: the background drifts steadily to the right across the clip (a window box moves about 135 px over 7 s at 640 px width), so the camera moves. Not usable as a fixed-camera ordinary reference |
| sitting | ORDINARY MOTION | no window stood out |

## What this shows

1. **Within a clip, the features do pick up changes in motion.** The flagged moments are real visible motion, confirmed by frame inspection.
2. **The flagged motion is ordinary expressive behaviour, not violence.** Gestures during an argument and facial movement are flagged alongside anything else. That is a false-positive risk for a "potential anomaly" alert.
3. **Camera motion blocks most of the clips.** Four of nine clips, including the walking reference, cannot be analysed.
4. **The features cannot tell ordinary movement from unusual movement.** Doing that needs labelled examples of unusual behaviour and of ordinary behaviour from matched conditions. None exist in this set.
5. **Some regions flags may be noise.** The `regions` feature counts blobs, so small changes can produce large z-scores when the clip has little variation. Two such flags were checked and were real head movement, but the rule needs a sanity check before any use.

## What is needed to go further

- Labelled examples of ordinary and unusual motion, under similar camera conditions, with sources recorded.
- A stable camera or a camera-motion compensation step, so the 30% camera rule removes fewer clips.
- Face or pose features only if there is a validated model for them and measured accuracy.
- A calibration step on a larger ordinary-activity set, so the z-thresholds come from real normal data rather than the clip itself.

## Not decided

- Whether the output should be shown in the dashboard. It is not wired in, because the result is not validated and would produce alerts on ordinary gestures.
- The wording "POTENTIAL ANOMALY DETECTED - REVIEW REQUIRED", which is your requested phrasing. The earlier fight-module wording was "Potential Fight Detected - Review Required". Please confirm which to use.
