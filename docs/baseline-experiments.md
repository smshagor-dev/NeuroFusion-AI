# Phase 3: baseline experiments

## Run after authorized DEAP ingestion
```sh
python -m pip install -r requirements-research.txt
python -m unittest discover -s tests -v
python -m neurofusion.baselines --features artifacts/deap-v1 --splits artifacts/deap-v1/splits.json --output artifacts/baselines-v1
```

Ten baseline configurations for each of two binary tasks: logistic regression, RBF SVM and random forest each on EEG-only, peripheral-only, and early concatenation; equal-weight availability-masked late fusion of two independently selected logistic models. No neural or real-time claim. The runner validates source hashes, trial alignment, participant coverage, channel masks and rating-derived targets. Hashes prove file consistency, not dataset authenticity. Partial cohorts require explicit opt-in and are development-only.

Outer participant folds follow Phase 1 manifest, inner GroupKFold defaults to four folds. Train-only median imputation and standardization are within each sklearn pipeline. Select hyperparameters by pooled inner held-out balanced accuracy; ties choose first listed value. SVM probabilities use a logistic mapping on selected inner out-of-fold decision scores (not outer labels); selection and calibration reuse inner predictions, so this is not an independent calibration study. LR and RF probabilities are native and not assumed calibrated. Later phases should compare nested independent calibration strategies. All-missing views use training prevalence, explicitly flagged; late fusion drops unavailable views and uses prior only if both absent. Scores include these trials; later selective evaluation will abstain.

Reports: trial-level outer predictions CSV, pooled balanced accuracy, macro-F1, Brier and negative log likelihood; participant-level means and valid participant counts; selected settings and input/output hashes. Balanced accuracy and macro-F1 are undefined for a participant with only one label; exclude such participants only from those means, disclose count. Fixed threshold 0.5 on reported probabilities. No significance tests or real-data performance reported until data access and full experiment run. Subject-disjoint does not imply stimulus-disjoint; shared stimuli remain a limitation.

Six new synthetic tests check nested prediction coverage, missing views, group leakage rejection, SVM calibration, RF scores, undefined metrics and held-out-label invariance. Tests are engineering evidence, not research outcomes.
