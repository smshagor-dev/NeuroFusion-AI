# Phase 4: Reliability-Aware Adaptive Multimodal Fusion (RAMF)

Candidate algorithm, not an established novelty or empirical improvement. Two fixed-C logistic experts operate on EEG and peripheral trial-level features. All four paired methods share the same expert predictions. Unlike the independently tuned Phase 3 LR baseline, the controlled ablation holds C=1 fixed. Report both comparisons separately.

For modality m, q_m is the fraction of finite features (within each DEAP view, equal features per channel). It measures availability, not validated physiological signal quality. From participant-disjoint inner out-of-fold predictions compute global Brier error g_m among available expert predictions. For quality bins [0,.25), [.25,.5), [.5,.75), [.75,1], estimate e_mk=(sum squared error + 20*g_m)/(n_mk+20). No outer-test labels or scores fit these estimates. Empty bins shrink to global error. An expert with no usable two-class training data is disabled; a modality never producing usable OOF predictions is excluded.

RAMF unnormalized weight is q_m/(0.01+e_mk) for available trained experts; normalize across available modalities and combine probabilities. Equal weighting, quality-only weighting and global-reliability-only weighting provide paired ablations. If all experts are missing, output training prevalence with zero weights and has_modality=false; this is a prior-only placeholder, not a valid affect inference. Phase 5 will add explicit abstention. Brier reliability weights are heuristics; they do not prove calibrated uncertainty. Missingness distribution shift and confidently wrong experts remain limitations.

Run after authorized DEAP ingestion:
```sh
python -m neurofusion.fusion --features artifacts/deap-v1 --splits artifacts/deap-v1/splits.json --output artifacts/ramf-v1
```

Local predictions contain both expert probabilities, effective quality, normalized weights and outer fold IDs. Metrics contain fold reliability tables, bin counts and hashes. The output is retrospective, not real-time. No individual brain activation inference. Synthetic tests validate mechanics only; empirical superiority, robustness and independent calibration remain untested. Future phases will implement predeclared corruption experiments and paired participant-level inference.
