# Initial research protocol (draft v0.1)

## Scope and estimand
Predict participant-reported valence and arousal from recorded physiological signals. Initial endpoint: separate binary tasks, high (>5) versus low (<=5) on DEAP's 1–9 scale. Sensitivity analysis excludes midpoint ratings. Do not equate ratings with objective emotion or infer regional neural activation from gaze, EEG classification, or peripheral physiology. Eye tracking is an optional later modality only on datasets with actual gaze measurements. Gesture controls are UI inputs, not affect labels.

## Related work and novelty boundary
- Koelstra et al., DEAP: https://doi.org/10.1109/T-AFFC.2011.15
- Emognition: https://doi.org/10.1038/s41597-022-01262-0
- Missing modality fusion is established: https://ieeexplore.ieee.org/document/5871582
- Recent EEG/eye missing modality and cross-dataset work: https://academic.oup.com/jcde/article/13/3/84/8440134
- Vytal and Hamann meta-analysis: https://doi.org/10.1162/jocn.2009.21366
- CerebrA atlas: https://nist.mni.mcgill.ca/cerebra/

The proposed contribution is a testable combination of explicit signal-quality weighting, calibrated selective prediction, controlled fault injection and provenance-separated visualization. Novelty is not established by this initial search; complete a structured literature review before fixing claims.

## Questions and hypotheses (proposed)
- RQ1: Does quality-aware fusion improve subject-held-out balanced accuracy versus equally weighted late fusion under predeclared sensor degradation?
- RQ2: Does quality-aware fusion reduce degradation under missing modalities compared with masked late fusion and best available unimodal baseline?
- RQ3: Does validation-only calibration and abstention improve risk at matched coverage compared with uncalibrated confidence?
- RQ4: What latency and memory cost accompany these improvements on a CPU-only reference system?

## Evaluation design
Use nested participant-disjoint cross-validation: five outer folds, four inner folds where feasible. Group by dataset plus participant; shared stimuli are a separate generalization limitation. All windows of a trial follow its participant. Fit preprocessing, imputation, model selection, normalization and calibration on appropriate training/inner validation partitions only. Outer test data never tunes parameters or thresholds. Report per-participant balanced accuracy, macro-F1, Brier score, negative log likelihood and calibration curves; disclose undefined class metrics. Report selective risk versus coverage, including all-missing abstention. Compare logistic regression, random forest, unimodal models, early fusion and equal-weight masked late fusion under identical splits. Predeclare corruption levels, random seeds and quality proxies before testing. Bootstrap paired participant-level differences with confidence intervals; adjust multiplicity for secondary comparisons. Report hardware, versions, latency distribution and memory.

## Data governance
Only authorized retrospective datasets at first. No new human collection without ethics review and informed consent. Raw signals, identifiable videos and participant manifests remain local. Verify licenses, checksums, actual labels, channel definitions, synchronization and dataset release before ingestion. Do not pool incompatible label scales or infer absent modalities. Cross-dataset evaluation is conditional on a defensible harmonization audit. Synthetic fixtures validate software only, never scientific performance.

## Visualization contract
Label atlas anatomy, published population-level associations, observed sensor signals and model estimates as distinct evidence types. Never label an atlas region as a live activation based on affect prediction. Display source, uncertainty and provenance. No clinical or employment-screening use.

## Phase 1 exit criteria
Protocol review, documented access and license conditions, verified data dictionary and leakage-resistant split tests. Actual dataset access and literature review remain pending.
