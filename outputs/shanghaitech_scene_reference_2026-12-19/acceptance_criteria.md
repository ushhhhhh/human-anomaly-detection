# Acceptance criteria (written before any ShanghaiTech data was used)

Question: does a per-scene normal reference clip set, used with the same calibration rule as the research
protocol, beat the current within-video robust z rule (app default, z >= 3.5)? And can a hybrid rule (flag only
when both agree) reduce false alarms without losing detection?

## Fixed design (no choice below depends on test results)
- Dataset: ShanghaiTech Campus, 13 scenes (scene = prefix of video id). Feature set: appearance_motion.
  Frame stride from configs/config.yaml (datasets.shanghaitech.frame_stride = 4).
- Per scene and per seed s in {0,1,2,3,4}: choose n = 8 normal TRAINING clips of that scene (random with seed s;
  all of a scene's training clips if it has fewer than 8). Split them with split_train_val: fit set builds the
  memory bank; calibration set = round(0.2 * n) clips.
- Threshold = 99th percentile of smoothed calibration scores. Test labels are never read for it.
- Test clips of the scene are scored by the fit-only model. Smoothing and event rules = configs/config.yaml.
- Within-video comparator: smoothed score z-scored against its own video's median and MAD; z >= 3.5 (app default).
- Hybrid: per frame, min(smoothed reference score / threshold, z / 3.5) >= 1, i.e. both rules flag the frame.
  Hybrid has no tuned parameter.

## Primary criteria for the reference-clip rule (all must hold)
- A1 Discrimination: over the 13 scenes, mean frame AUC of the reference rule >= mean frame AUC of the within-video
  rule + 0.02, and the reference rule has the higher per-scene mean frame AUC in at least 9 of 13 scenes.
- A2 Detection: mean over scenes of event F1 @0.5 for the reference rule >= that of the within-video rule.
- A3 False positives: mean over scenes of frame FPR for the reference rule <= within-video FPR + 0.05, AND total
  false-alarm events (mean over seeds, summed over scenes) <= 1.5 x the within-video total.
- A4 Stability: mean over scenes of the seed-to-seed range of frame AUC (reference rule) <= 0.10.
- A5 Leakage: automated checks pass for every run (test clips disjoint from fit and calibration clips; the
  threshold uses calibration scores only).

## Secondary criteria for the hybrid rule (all must hold to say "reduces false positives without losing detection")
- H1 Mean over scenes of hybrid frame FPR <= within-video frame FPR + 0.02.
- H2 Mean over scenes of hybrid frame F1 >= within-video frame F1, and hybrid event F1 @0.5 >= within-video event F1.
- H3 Hybrid total false-alarm events <= within-video total false-alarm events.

## Decision rule
- "Criteria met" is reported only if A1-A5 all hold. H1-H3 decide only whether the hybrid is worth a further test.
- Meeting the criteria does NOT change the production anomaly rule. That needs a separate, explicit approval.
- Missing any criterion means the reference-clip rule is not adopted.
