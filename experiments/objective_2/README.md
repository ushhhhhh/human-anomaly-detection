# Experiment 2 - Appearance-only vs appearance + motion

`python main.py objective2` (dataset: `objective_2.dataset`, default `ucsd_ped2`)

Trains the same k-NN normality model with `feature_set` = `appearance`, `appearance_motion`
and `motion` (ablation). The smoothing, threshold protocol and evaluation are identical,
so only the feature differs between runs.

Results: `outputs/metrics/objective_2/feature_comparison.csv`, `motion_feature_separability.csv`,
figures in `outputs/graphs/objective_2/`.
Code: `src/features/motion.py` (frame differencing) and `src/models/baseline.py` (fusion).
