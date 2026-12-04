# Reliability-aware multimodal affective state estimation under sensor degradation with calibrated abstention and evidence-aware visualization

**Working manuscript — not for submission.** Empirical results are pending authorized data access. Author list, affiliations and correspondence require author confirmation.

## Abstract (provisional; replace after evaluation)
Physiological affect estimation is complicated by heterogeneous measurements, unavailable channels and uncertain predictions. This study proposes a lightweight reliability-aware adaptive multimodal fusion (RAMF) procedure for predicting binary participant-reported valence and arousal. Modality-specific logistic experts are combined using feature availability and cross-fitted probability error estimates. A separate participant calibration partition determines a probability mapping and confidence threshold. The evaluation protocol contrasts the procedure with conventional classifiers and controlled fusion ablations under fixed feature-space perturbations, using participant-disjoint validation and paired participant-level analysis. A local visualization interface separates structural anatomy, recorded sensor samples and statistical predictions. The software pipeline has been exercised on synthetic fixtures; evaluation on authorized human data has not been performed. No empirical improvement, physiological robustness, or clinical validity is established.

## Introduction
Affective ratings provide an operational target rather than direct access to an individual's emotional experience. The DEAP dataset offers paired EEG, peripheral physiological signals and self-reported ratings [1]. The practical challenge is not merely combining measurements: a modality may be partially unavailable or systematically unreliable. Prior work explicitly models cross-modal credibility [2], addresses missing modalities across datasets [3] and evaluates cross-subject models under modality loss and noise [4]. Thus reliability weighting, incomplete-modality recognition and corruption testing are established research directions, not novelty claims of this study.

We examine whether a compact fusion rule conditioned on feature completeness and held-out prediction errors offers a useful trade-off among discrimination, probabilistic error and selective coverage. Calibration and selective classification have established methodological precedents [5,6]. The candidate contribution is the specific shrunk Brier-error weighting rule, its paired fixed-expert ablations, and transparent separation of anatomy from model output. Its comparative value remains a hypothesis. A targeted literature scan is recorded separately; a systematic review and stronger direct comparisons are still required.

## Results
**PENDING EMPIRICAL EVIDENCE.** No accuracy, effect size, confidence interval, significance, actual latency or participant outcome is reported.

Planned reporting order:
1. Verified cohort, label distributions, exclusions and feature availability; distinguish expected and observed counts.
2. Subject-disjoint baseline performance; report EEG-only, peripheral-only, early and masked late fusion for both endpoints.
3. Fixed-expert fusion ablations, calibration fallbacks and achieved coverage.
4. Prespecified feature-space robustness outcomes and all twelve paired contrasts, including null or unfavorable outcomes.
5. Conditional confidence intervals, Holm-adjusted p-values and eligible participant counts.
6. CPU feature-inference timings and separate, explicitly scoped visualization/runtime engineering validation.

The tables and figures must be generated from verified local artifacts and checked by the authors. Synthetic CI results must not populate empirical tables.

## Discussion (provisional)
RAMF is an interpretable heuristic rather than an optimal or causal estimator. A finite-feature fraction measures availability, not sensor fidelity. Finite-valued corruptions may pass this proxy unchanged; reliability bins learned on clean training data may not transfer to unseen corruption. Partial modality availability and calibration fallback may also interact with class imbalance. The experiment estimates generalization to held-out participants of one dataset, not to independent stimuli, devices, populations or clinical contexts. Overlapping cross-validation training sets and shared stimuli limit inferential independence. Conditional participant resampling does not account for full retraining variability.

The 80% calibration coverage setting is a target, not a guarantee of test coverage or bounded error. Selective risk comparisons at unequal coverage are descriptive. Neither entropy nor expert coefficients establish causal or epistemic uncertainty. Structural atlases and population-level neuroimaging associations [7,8] do not localize an individual's emotional state. The browser prototype uses a synthetic phantom until authorized atlas assets are independently validated. The gaze and gesture interfaces do not provide affect labels, and trial-level models do not establish continuous real-time emotion inference. Discuss observed findings, including negative results, only after analysis.

## Methods
### Dataset and endpoint
The planned primary dataset is the authorized DEAP preprocessed Python release [1]. Its documented design comprises 32 participants, 40 trials per participant, 32 EEG and eight peripheral channels, 128 Hz sampling, three seconds of baseline and 60 seconds of stimulus. These are expected counts, not audited observations. Each endpoint is binary: rating strictly above 5 on the 1–9 scale versus rating at most 5. The midpoint-exclusion sensitivity analysis from the initial protocol is not implemented and remains outstanding. The release channel order, units, labels, access terms and cohort integrity must be checked before interpreting results.

### Feature extraction
The adapter expects a 40 × 40 × 8064 signal array and 40 × 4 ratings for each participant. Existing preprocessed EEG is not filtered a second time. Subtract the prestimulus channel mean. Estimate power spectral density using Welch's method with 256-sample windows, 128-sample overlap and constant detrending. Log band powers use [4,8), [8,13), [13,30) and [30,45) Hz, floored at 1e-20 before natural logarithm. This yields 128 EEG features. For each of eight peripheral channels compute stimulus mean after baseline subtraction, standard deviation and mean absolute adjacent difference (24 features). Reject nonfinite or at least 99% flat stimulus channels and mark their features missing. No learned population statistic is fitted during feature extraction. Mean subtraction is not spectral baseline normalization.

### Participant-disjoint models
Generate five deterministic outer folds with seed 42. For the conventional baseline suite, select hyperparameters with four inner group folds; median imputation and standardization are fitted inside training pipelines. Compare LR (C = 0.1, 1, 10), RBF SVM (same C grid), and random forest (100 trees, minimum leaf sizes 1, 4, 10) for each view and early concatenation, plus equal-weight masked LR late fusion. SVM probability mapping uses selected inner held-out scores; selection and mapping reuse those scores, a limitation. The controlled RAMF ablations instead use C = 1 for both logistic experts to isolate weighting.

### Reliability-aware adaptive multimodal fusion
For modality m, define q_m as its fraction of finite features. Let p_im denote the inner out-of-fold probability and y_i the binary outcome for an available modality. Its global Brier error g_m is the mean of (p_im-y_i)^2 across available cross-fitted rows. Partition q_m into four intervals using edges 0.25, 0.5 and 0.75. In bin k, estimate

e_mk = (sum_i (p_im-y_i)^2 + 20 g_m) / (n_mk + 20).

Unavailable experts or experts without usable training evidence are excluded. For eligible experts let r_m = q_m/(0.01+e_mk), w_m = r_m/sum_j r_j, and p_fused = sum_m w_m p_m. Equal, availability-only and global-error-only weights are controlled ablations using the same predictions. Empty quality bins shrink to the global error. If no eligible expert is available, retain the fitting-set class prevalence only as a flagged evaluation placeholder and abstain.

### Calibration and selective prediction
For each outer fold reserve ceil(25%) of training participants (at least two) as an independent calibration group. The remainder alone fits experts and cross-fitted reliability. Apply a positive-slope logistic mapping to clipped fused logits using available calibration examples; explicitly fall back to identity if fewer than 20 available examples, only one class, or nonpositive slope. Choose a confidence threshold using the calibration set to target 80% total coverage, including ties. Evaluate frozen thresholds on outer test data. Report Brier score, negative log likelihood, positive-class ten-bin ECE, balanced accuracy, macro-F1, coverage and error among accepted predictions. Predictive binary entropy is descriptive. Explain each logistic expert through standardized/imputed feature times coefficient plus intercept; raw fusion contributions are weighted expert deviations from the fitting prevalence, not calibrated-output attributions.

### Controlled robustness and statistics
Fit models and calibration once per task/fold on unperturbed inputs. Apply only held-out feature perturbations: grouped EEG and peripheral dropout at 25%, 50%, 75%; Gaussian noise at 0.25, 0.5, 1 training SD; positive shifts at 0.5, 1, 2 training SD; complete EEG, peripheral and joint loss. Three repeats for stochastic families, common random directions across severity and common perturbations across methods/tasks. Thirty-four scenarios including clean, six methods and two endpoints define 408 cells, not 408 independent samples.

The twelve prospective contrasts are specified in docs/statistical-analysis.md. Average relevant paired scenario differences within each participant, then compute participant-bootstrap marginal 95% percentile intervals (10,000 draws), two-sided paired sign-flip p-values (exact for at most 16 participants, otherwise 10,000 draws with plus-one correction), Cohen's dz and one Holm adjustment family of twelve. Sign-flip validity depends on symmetry/exchangeability; treat inference as conditional on fixed out-of-fold predictions. Single-class participants have undefined balanced accuracy and are excluded pairwise only for that endpoint. No selective-risk superiority is claimed without comparable coverage.

### Visualization and runtime
A local React/TypeScript and Three.js viewer displays structural labels and three orthogonal slices from an aligned RAS+ NIfTI export. Voxel surface rendering and stride downsampling are visualization approximations. The FastAPI loopback gateway supports gaze and EEG samples, configurable OSC relay and compatible 152-feature trial inference. Raw streams and gestures do not drive affect predictions. JSON model bundles store frozen preprocessing, coefficients, reliability and calibration; CPU benchmark excludes acquisition, feature extraction and transport.

### Ethics
No new human data were collected for the current software work. Before secondary analysis, confirm authorized dataset use, applicable institutional review requirements and original consent scope. No ethics approval, exemption number, funding, conflict declaration or author contribution is inferred.

### Code availability
Development code currently resides in the private repository https://github.com/smshagor-dev/NeuroFusion-AI. Public release, immutable version, license and archival identifier remain to be confirmed before submission.

## Data availability
The intended DEAP release is available through the dataset custodians subject to their access and use terms: https://www.eecs.qmul.ac.uk/mmv/datasets/deap/download.html. No raw or participant-level data accompany this draft. Authorized access and reproducibility-compatible sharing of derived aggregates remain unconfirmed. CerebrA is a candidate anatomical reference, not an analyzed dataset in the current work.

## References
1. Koelstra, S. et al. DEAP: a database for emotion analysis using physiological signals. IEEE Trans. Affect. Comput. 3, 18–31 (2012). https://doi.org/10.1109/T-AFFC.2011.15
2. Zhang, Y. et al. Cross-modal credibility modelling for EEG-based multimodal emotion recognition. J. Neural Eng. 21, 026040 (2024). https://doi.org/10.1088/1741-2552/ad3987
3. Joint learning across multi-source datasets for multi-modal emotion recognition under missing modalities. J. Comput. Des. Eng. (2026). https://academic.oup.com/jcde/article/13/3/84/8440134 (complete bibliographic metadata before submission).
4. Cross-subject emotion recognition with CT-ELCAN: leveraging cross-modal transformer and enhanced learning-classify adversarial network. https://pmc.ncbi.nlm.nih.gov/articles/PMC12109479/ (complete bibliographic metadata before submission).
5. Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. On calibration of modern neural networks. Proc. ICML, PMLR 70, 1321–1330 (2017). https://proceedings.mlr.press/v70/guo17a.html
6. Geifman, Y. & El-Yaniv, R. Selective classification for deep neural networks. NeurIPS 30 (2017). https://papers.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html
7. Vytal, K. & Hamann, S. Neuroimaging support for discrete neural correlates of basic emotions: a voxel-based meta-analysis. J. Cogn. Neurosci. 22, 2864–2885 (2010). https://doi.org/10.1162/jocn.2009.21366
8. Manera, A. L., Dadar, M., Fonov, V. & Collins, D. L. CerebrA, registration and manual label correction of Mindboggle-101 atlas for MNI-ICBM152 template. Sci. Data 7, 237 (2020). https://doi.org/10.1038/s41597-020-0557-9

## Declarations (author confirmation required)
Author contributions; competing interests; funding; acknowledgements; institutional affiliation; AI-assisted drafting disclosure as required by journal policy. Do not submit placeholders.
