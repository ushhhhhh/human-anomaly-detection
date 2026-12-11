## Objective 1 - Event-level evaluation (ucsd_ped2, appearance features)

- Test videos with frame labels: 12 (2010 frames, 1648 anomalous)
- Ground-truth events: 12
- Threshold: 99.0th percentile of normal-validation scores (3 held-out normal training videos); min event length 5, merge gap 10
- Matching: one-to-one greedy, TP if tIoU >= 0.5

### Frame-level vs event-level

| variant | frame_auc | frame_precision | frame_recall | frame_f1 | event_tp | event_fp | event_fn | event_precision | event_recall | event_f1 | false_alarms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| raw scores | 0.753 | 0.983 | 0.213 | 0.350 | 1 | 8 | 11 | 0.111 | 0.083 | 0.095 | 0 |
| smoothed (gaussian, w=15) | 0.776 | 1.000 | 0.251 | 0.402 | 1 | 9 | 11 | 0.100 | 0.083 | 0.091 | 0 |

### Event metrics by tIoU threshold

| variant | tiou_threshold | event_tp | event_fp | event_fn | event_precision | event_recall | event_f1 |
|---|---|---|---|---|---|---|---|
| raw scores | 0.100 | 6 | 3 | 6 | 0.667 | 0.500 | 0.571 |
| raw scores | 0.250 | 5 | 4 | 7 | 0.556 | 0.417 | 0.476 |
| raw scores | 0.500 | 1 | 8 | 11 | 0.111 | 0.083 | 0.095 |
| raw scores | 0.750 | 1 | 8 | 11 | 0.111 | 0.083 | 0.095 |
| smoothed (gaussian, w=15) | 0.100 | 6 | 4 | 6 | 0.600 | 0.500 | 0.545 |
| smoothed (gaussian, w=15) | 0.250 | 4 | 6 | 8 | 0.400 | 0.333 | 0.364 |
| smoothed (gaussian, w=15) | 0.500 | 1 | 9 | 11 | 0.100 | 0.083 | 0.091 |
| smoothed (gaussian, w=15) | 0.750 | 1 | 9 | 11 | 0.100 | 0.083 | 0.091 |
