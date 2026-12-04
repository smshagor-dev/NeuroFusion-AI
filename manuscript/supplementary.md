# Supplementary information — working draft
No empirical tables or figures are included. Expected evidence only.

## S1. Reproducible algorithm
See docs/deap-ingestion.md, docs/ramf.md, docs/uncertainty.md and docs/robustness.md for feature schema, fit partitions, formulas and fault levels. The experiment code is authoritative. Record every source checksum and actual dataset dictionary. Record all fold-level hyperparameters and calibration fallbacks.

## S2. Planned result tables
Table S1: participant/trial flow, class distributions and missing channels.
Table S2: all 20 baseline task/model combinations with actual eligible participant counts.
Table S3: four fixed-expert fusion variants per endpoint.
Table S4: raw/calibrated selective evaluations, availability and coverage.
Table S5: all 408 paired fault cells; do not treat as independent.
Table S6: twelve paired contrasts with marginal intervals, effect sizes and adjusted p-values.
Table S7: CPU-only benchmark metadata and limitations.

## S3. Planned figures
Aggregate contrast forest plot, dropout sensitivity and fixed-gate risk/coverage scatter from neurofusion.figures; no synthetic fixture illustration as empirical evidence. Export SVG and 300-dpi PNG. Add actual reliability diagrams and matched-coverage analysis only once implemented and evaluated.

## S4. Reproduction
Use Python 3.11 in a virtual environment and install requirements-analysis.txt; obtain authorized DEAP files and use the exact preprocessed release. Run:
```sh
python -m neurofusion.deap --input data/local/data_preprocessed_python --output artifacts/deap-v1 --trusted-official-pickle
python -m neurofusion.splits --input artifacts/deap-v1/trials.csv --output artifacts/deap-v1/splits.json --folds 5 --seed 42
python -m neurofusion.experiment --features artifacts/deap-v1 --splits artifacts/deap-v1/splits.json --output artifacts/full-v1
python -m neurofusion.publication --experiment artifacts/full-v1
```
Only unpickle trusted official files in an isolated environment. The full runner has not been executed on actual data. Preserve commit, clean source status, environment, manifest hashes and local restricted predictions. Review data agreement before releasing anything, including derived outputs and weights. No restricted files belong in Git or a public supplement.

## S5. Software validation
Synthetic fixtures exercise splits, feature extraction, modeling, fusion, calibration, robustness, statistics, visualization contracts and stream interfaces. CI success is engineering evidence only. Browser interaction, physical device integration and actual atlas import need independent validation. Include actual measured evidence only when collected.

## S6. Remaining protocol gaps
Midpoint exclusion, matched-coverage comparison, unimodal fault benchmarks on identical frozen partitions, memory profiling, modern baseline selection, external dataset validation and full retraining uncertainty are unresolved. Either complete or explicitly narrow original hypotheses before submitting.
