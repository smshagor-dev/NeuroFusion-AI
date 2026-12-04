# CASE independent replication — verified empirical results (4 December 2026)

Source run [47398234399](https://github.com/smshagor-dev/NeuroFusion-AI/actions/runs/47398234399), commit cf35cd93eefda30beaa4edae9f5bc7669940b805, [artifact 15873378702](https://github.com/smshagor-dev/NeuroFusion-AI/actions/runs/47398234399/artifacts/15873378702). Downloaded ZIP SHA-256 independently matched the workflow log: 5eed1572cbfe7d2b664428cb1ebd534a695b395163fa7adabb1088ed6b0a0c0e. Dataset DOI 10.6084/m9.figshare.8869157.v1; source CASE_full.zip, 4553720945 bytes, source MD5 5e679ce69d6602c5f8225f03c489df76, source SHA-256 03818aa2e017e53ca7f7c9a39e9268ec6eeb7afd5ee245d5745f258e9e3c554e (reported in the artifact, not independently re-downloaded for this review).

All 30 participants, 240 synchronized windows, 123 high-valence and 115 high-arousal labels. Both protocols have 308 cells and 10 paired contrasts. Source alignment records show onset differences from -1 to 66 ms; all windows have 360 annotation and 18,000 physiological samples. No individual outcome values reproduced here. These are peripheral-only within-dataset fits, not trained-model transfer or EEG replication.

## Clean classification and probability error

| Protocol | Endpoint | Model | Balanced accuracy | Brier | Mean dropout Brier |
|---|---|---|---:|---:|---:|
| Subject | Valence | Prevalence | 0.530019 | 0.250077 | 0.250077 |
| Subject | Valence | Equal | 0.551178 | 0.267517 | 0.269069 |
| Subject | Valence | Quality | 0.551178 | 0.267517 | 0.270410 |
| Subject | Valence | Global | 0.534292 | 0.266362 | 0.268133 |
| Subject | Valence | RAMF | 0.534292 | 0.266362 | 0.269559 |
| Subject | Valence | Augmented equal | 0.516364 | 0.252344 | 0.253444 |
| Subject | Valence | Augmented RAMF | 0.520638 | 0.252216 | 0.253392 |
| Subject | Arousal | Prevalence | 0.491652 | 0.251890 | 0.251890 |
| Subject | Arousal | Equal | 0.489391 | 0.274322 | 0.277631 |
| Subject | Arousal | Quality | 0.489391 | 0.274322 | 0.279683 |
| Subject | Arousal | Global | 0.485043 | 0.274341 | 0.277757 |
| Subject | Arousal | RAMF | 0.485043 | 0.274341 | 0.279811 |
| Subject | Arousal | Augmented equal | 0.444522 | 0.257462 | 0.258072 |
| Subject | Arousal | Augmented RAMF | 0.440522 | 0.257412 | 0.258365 |
| Subject + video | Valence | Prevalence | 0.417031 | 0.262157 | 0.262157 |
| Subject + video | Valence | Equal | 0.517198 | 0.276913 | 0.281887 |
| Subject + video | Valence | Quality | 0.517198 | 0.276913 | 0.282628 |
| Subject + video | Valence | Global | 0.508443 | 0.276372 | 0.281625 |
| Subject + video | Valence | RAMF | 0.508443 | 0.276372 | 0.282403 |
| Subject + video | Valence | Augmented equal | 0.460600 | 0.265709 | 0.266324 |
| Subject + video | Valence | Augmented RAMF | 0.464874 | 0.265603 | 0.266767 |
| Subject + video | Arousal | Prevalence | 0.414435 | 0.265404 | 0.265404 |
| Subject + video | Arousal | Equal | 0.472000 | 0.293380 | 0.293911 |
| Subject + video | Arousal | Quality | 0.472000 | 0.293380 | 0.296443 |
| Subject + video | Arousal | Global | 0.459304 | 0.293961 | 0.294519 |
| Subject + video | Arousal | RAMF | 0.459304 | 0.293961 | 0.297015 |
| Subject + video | Arousal | Augmented equal | 0.420522 | 0.271863 | 0.272116 |
| Subject + video | Arousal | Augmented RAMF | 0.420522 | 0.271930 | 0.272425 |

## Paired contrasts: all outcomes

Positive Brier difference favors candidate. Bootstrap intervals are marginal, not simultaneous. The attached CSV retains all 20 contrasts with effect sizes and adjusted p-values. Independently recomputed all 20 mean paired differences using aggregate scenario Brier differences (equal eight windows per subject) and both ten-test Holm families; matched the reported values within 1e-12. Participant-level prediction rows and resampled differences were not available, so confidence intervals, effect sizes and sign-flip p-values remain reported rather than independently reconstructed. Minimum Holm p=0.246975 for subject-only, 0.098990 for subject-plus-video. No significant contrast in either direction. Fold-specific prevalence is not a universal constant classifier; its pooled balanced accuracy need not be exactly 0.5.

## Claim boundary

The original BCMI dropout advantage did not replicate on CASE. Augmentation reduces Brier error relative to unregularized fusion but does not beat prevalence, and adaptive weighting has no significant advantage over the matching augmented equal control. Unseen-video holdout reduces original RAMF balanced accuracy from 0.5343 to 0.5084 (valence) and from 0.4850 to 0.4593 (arousal); this is a descriptive protocol comparison, not a significance test of the generalization gap. No universal robustness or accurate affect recognition claim is supported. Preserve the negative result alongside the BCMI positive exploratory contrasts. The CASE cohort is independent of BCMI but lacks EEG; external EEG validation is still unresolved. Do not equate 616 cells with independent observations or pool the two cohorts as exchangeable. Final BSPC manuscript remains blocked pending expanded BCMI and independent EEG evidence, method/claim review and author declarations.
