# Phase 9 — prospective statistical analysis plan

Freeze the analysis before accessing outcomes. This plan operationalizes the earlier RQs; it is not a registered trial or evidence of novelty. Twelve planned paired contrasts (six for each rating task): raw RAMF versus equal fusion under grouped channel dropout for Brier and balanced accuracy; raw RAMF versus quality-only and global reliability for dropout Brier; raw RAMF versus equal fusion under Gaussian noise and positive feature shifts for Brier; calibrated versus raw RAMF on clean input for Brier. Positive differences favor the candidate. Treat all twelve as one Holm family, including undefined comparisons. Report unadjusted two-sided 95% percentile bootstrap intervals (not simultaneous intervals) and Holm-adjusted sign-flip p-values. Do not select only favorable tasks or scenarios.

Participant is the unit of analysis. Compute each participant's metric in every relevant severity/repeat cell; average paired differences within participant before inference. All repeats and levels have equal weight within a contrast. Missing balanced accuracy for single-class participants is excluded pairwise and counted. Brier includes all trials, including explicitly flagged prior-only estimates. Separate availability, accepted coverage and selective risk are descriptive; risk at differing coverage is not a matched comparison. Matched-coverage inference and physical sensor validation remain separate work.

Bootstrap participants with replacement, 10,000 draws by default. Paired sign-flip exact for at most 16 participants, otherwise 10,000 Monte Carlo draws with plus-one correction. Cohen's dz is mean paired difference divided by sample SD (undefined for zero variance). Sign flips assume exchangeability/symmetry of paired differences. These intervals/tests are conditional on fixed cross-validated predictions, not a retraining bootstrap; overlapping fold fits and shared stimulus effects can induce dependence. Treat significance as exploratory/conditional and do not claim independent external validation. No trial-level pseudo-replication. Report sample size and exclusions. No tuning on outer outcomes.

Run after authorized full DEAP ingestion:
```sh
python -m neurofusion.robustness --features artifacts/deap-v1 --splits artifacts/deap-v1/splits.json --output artifacts/robustness-v1
python -m neurofusion.statistics --features artifacts/deap-v1 --splits artifacts/deap-v1/splits.json --robustness artifacts/robustness-v1 --output artifacts/statistics-v1
```
The analyzer verifies artifact hashes, full pairing, every target and fold, and all-loss invariants. Outputs local contrasts.csv, descriptive.csv, statistics.json. No empirical data are bundled. Synthetic CI executes the full 408-cell design on a small fixture only to verify mechanics. Do not publish fixture scores as research results.

## Aggregate figures and one-command runner
Install requirements-analysis.txt. Run python -m neurofusion.figures --statistics artifacts/statistics-v1 --output artifacts/figures-v1 to generate three SVG and 300-dpi PNG figure pairs: paired contrasts with marginal intervals, dropout Brier sensitivity, and scenario risk/coverage scatter (not matched-coverage curves). Fixture plots carry a development-only warning. The full runner requires all 32 participants, five outer folds and fixed seed 42; it invokes baseline, fusion, uncertainty, robustness, statistics, figures and both fold-0 runtime exports. CPU feature-inference timings exclude capture and transport. No participant-level output is suitable for public release without authorization. The completion manifest is written last and records input/output hashes, runtime metadata, tracked source changes and timings. Incomplete runs are not marked completed; use a new output directory.

```sh
python -m pip install -r requirements-analysis.txt
python -m neurofusion.experiment --features artifacts/deap-v1 --splits artifacts/deap-v1/splits.json --output artifacts/full-v1
```
The full empirical runner has not been executed because authorized data are unavailable. Synthetic 408-cell execution is covered by the statistics regression test; plotting is independently exercised on a synthetic aggregate fixture.
