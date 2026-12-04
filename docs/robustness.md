# Phase 6: frozen-model robustness protocol

The initial stress suite operates on extracted DEAP features, not raw EEG or live sensor signals. Synthetic feature perturbations do not establish physical artifact tolerance or real-world distribution shift. The availability-based RAMF score cannot identify finite-valued Gaussian noise solely from feature completeness; this is a deliberate limitation to evaluate, not an asserted advantage.

## Fixed design
Use Phase 5 participant-disjoint outer, expert-fit and calibration partitions. Estimate feature scales from expert-fit rows only; population SD of finite training features, zero for absent or constant columns. Expert weights, reliability bins, calibrators and thresholds are fit once per task/fold and frozen across all scenarios. Test labels enter metrics only. Corrupted variants share original participant and trial identifiers, so repeats are not independent samples.

Default scenarios: clean (1); independent channel dropout in EEG and peripheral views at 25%, 50%, 75% Bernoulli probability (18 cases total across three repeats); Gaussian noise on both views at 0.25, 0.5, 1 training SD (9 cases across three repeats); positive feature offset on both views at 0.5, 1, 2 training SD (3 deterministic cases); complete EEG loss, peripheral loss, both loss (3 deterministic cases). Total 34 scenarios. Grouped dropout masks remove all features of a channel together; the same random uniforms/noise direction are reused across levels within a fold and repeat. Seeds derive from base seed, fold, family and repeat. Same perturbations for both tasks and all methods. Existing NaNs remain missing. Levels are prospective engineering stress settings, not physical noise units or clinically meaningful cutoffs.

Compare six methods: equal, quality-only, global reliability, RAMF (raw), and equal/RAMF calibrated. Two tasks yield 408 task/method/scenario cells by default. Each cell has the same trial IDs; do not treat cells as independent observations. Clean calibration thresholds target 80% total coverage and are not retuned after faults. All-missing outputs are prior placeholders with mandatory abstention. Report availability, actual coverage, selective risk, Brier, NLL, balanced accuracy, macro-F1, available-only metrics, positive-class ECE, probability shift from clean and fusion weights. Selective risk alone is not comparable at unequal coverage. Later participant-clustered inference must average repeated perturbations within participant and account for multiplicity; no significance claims yet.

Run after authorized DEAP ingestion:
```sh
python -m neurofusion.robustness --features artifacts/deap-v1 --splits artifacts/deap-v1/splits.json --output artifacts/robustness-v1
```

Local predictions.csv and metrics.json retain matched trial identities, scenario definitions, fixed thresholds, seed and provenance hashes. Never commit participant-level outputs. Ten synthetic tests exercise scale, deterministic paired corruptions, masks, clean equivalence, test-label isolation and all-missing abstention. Full empirical validation remains blocked by authorized DEAP access. Phase 9 must run the full experiment on real data and compute paired statistical uncertainty, not report synthetic fixture results.
