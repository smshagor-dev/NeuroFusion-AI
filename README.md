# NeuroFusion AI

Research prototype for uncertainty-aware multimodal affective-state estimation and evidence-aware 3D brain visualization. This is not a clinical tool, a mind reader, or an estimator of individual regional brain activation.

## Phase 1
- [Research protocol](docs/research-protocol.md)
- [Dataset registry](configs/datasets.json)
- Deterministic participant-disjoint split generation and validation.
- No participant data, model weights, or empirical results are included yet.

## Run
Python 3.10+; no third-party dependencies for the foundation.
```sh
python -m unittest discover -s tests -v
python -m neurofusion.splits --input data/local/trials.csv --output artifacts/splits.json --folds 5 --seed 42
```
Input CSV columns: dataset, participant_id, trial_id (one row per trial; IDs must be pseudonymous). Output contains fold assignments, input SHA-256 and seed. Never commit participant-level manifests or raw datasets. Obtain authorized dataset access first.

## Research stages
1. Protocol and data contracts.
2. Authorized data ingestion and signal quality checks.
3. Unimodal and late-fusion baselines.
4. Reliability-aware fusion and uncertainty calibration.
5. Missing/noisy modality stress testing and subject-disjoint validation.
6. Evidence-aware atlas/MRI viewer and real-time interaction.
7. Statistical analysis and reproducibility package.

All proposed hypotheses are untested; no performance or novelty claim is established.

## Interactive Brain Studio
[Local setup, authorized atlas conversion and prediction import](docs/brain-studio.md). The default phantom is synthetic; actual CerebrA assets are not bundled. Run `cd studio && npm install && npm run dev` for local exploration.

## Full statistical experiment
[Prospective analysis plan and local runner](docs/statistical-analysis.md). The full empirical experiment remains pending authorized DEAP access; CI synthetic fixtures are not empirical evidence.

## Publication package (working draft; blocked)
[Manuscript](manuscript/article.md) · [Related-work audit](manuscript/related-work.md) · [Supplementary draft](manuscript/supplementary.md) · [Readiness checklist](manuscript/readiness.md). No empirical findings are claimed. Run `python -m neurofusion.publication --experiment artifacts/full-v1` after authorized data execution for an integrity check only.

### Target journal
Biomedical Signal Processing and Control (Elsevier), Full Paper, subscription route. [Journal-formatted working LaTeX manuscript](manuscript/bspc/main.tex) and [format/build instructions](manuscript/bspc/README.md). Empirical results remain pending.
