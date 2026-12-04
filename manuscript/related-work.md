# Targeted literature audit (not systematic)
Searches: DEAP physiological signals; EEG multimodal credibility; missing-modality EEG emotion recognition; cross-subject modality loss/noise; probability calibration; selective classification; CerebrA and neuroimaging emotion meta-analysis. Screening based on publisher/abstract records on 2026-12-04; not exhaustive and no full-text systematic review claimed.

| Source | Relevant evidence | Consequence for claims |
|---|---|---|
| [Koelstra et al.](https://doi.org/10.1109/T-AFFC.2011.15) | Dataset and rating-based affect benchmark | No dataset novelty |
| [Zhang et al. 2024](https://doi.org/10.1088/1741-2552/ad3987) | Cross-modal consistency and credibility modeling; subject-dependent evaluation reported in abstract | Reliability-aware fusion already exists; compare concrete differences |
| [Joint learning across multi-source datasets](https://academic.oup.com/jcde/article/13/3/84/8440134) | EEG/eye feature reconstruction and cross-dataset missing modalities | Missing-modality and cross-dataset novelty cannot be assumed |
| [CT-ELCAN](https://pmc.ncbi.nlm.nih.gov/articles/PMC12109479/) | Cross-subject emotion recognition, modality removal and noise experiments | Fault injection and cross-subject evaluation are not novel alone |
| [EEG fusion review](https://doi.org/10.1016/j.neucom.2025.132235) | Survey of EEG multimodal fusion | Expand reference screening and direct baseline selection |
| [Guo et al.](https://proceedings.mlr.press/v70/guo17a.html) | Calibration methods | Calibration is established; our logistic mapping is not novel |
| [Geifman and El-Yaniv](https://papers.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) | Selective prediction | Abstention is established |
| [Manera et al.](https://doi.org/10.1038/s41597-020-0557-9) | Anatomical atlas | Structural labels do not measure activation |
| [Vytal and Hamann](https://doi.org/10.1162/jocn.2009.21366) | Population neuroimaging meta-analysis | Cannot infer individual brain regions from physiological classifier |

Candidate distinction: availability-conditioned shrinkage of cross-fitted Brier errors, fixed-expert paired ablation and separately calibrated selective decisions on participant-disjoint partitions. This is a proposed combination, not a verified first. Before submission review full papers, expand reproducible search across scholarly databases, record inclusion criteria, complete reference metadata and compare strong modern methods under compatible partitions. Do not report published accuracy as directly comparable unless datasets, target definitions and splits match.
