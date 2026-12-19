# UCSD Ped2 protocol check

Saved checkpoints, threshold from normal validation scores, shared evaluate_scores routine.
No training was run and no checkpoint or existing output was written.

| feature set | threshold | frame AUC | per-video-norm AUC | frame F1 | frame acc. | event F1 @0.5 | false-alarm events |
|---|---|---|---|---|---|---|---|
| appearance | 1.197 | 0.776 | 0.742 | 0.402 | 0.386 | 0.091 | 0 |
| appearance_motion | 1.578 | 0.797 | 0.842 | 0.737 | 0.649 | 0.519 | 2 |
| motion | 0.779 | 0.751 | 0.796 | 0.803 | 0.704 | 0.6 | 3 |

Anomalous share of test frames: 0.820.

Constant predictors on the same frames:

| predictor | frame F1 | frame FPR | event F1 @0.5 |
|---|---|---|---|
| flag every frame | 0.901 | 1.000 | 0.917 |
| flag no frame | 0.000 | 0.000 | 0.000 |
