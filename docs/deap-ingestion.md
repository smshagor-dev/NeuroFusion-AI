# Phase 2: DEAP ingestion and feature extraction

## Obtain authorized data
Request the official preprocessed Python release at https://www.eecs.qmul.ac.uk/mmv/datasets/deap/download.html and accept the applicable terms. Do not redistribute data or commit it. The software does not bypass access restrictions. Verify archive integrity using any publisher-provided checksums; locally computed hashes record identity but are not proof of authenticity.

Expected release: s01.dat through s32.dat; 40 trials per participant, 40 channels, 8064 samples at 128 Hz. First 32 channels EEG, remaining eight peripheral. First 384 samples are prestimulus baseline. The official EEG preprocessing already includes 4–45 Hz filtering and EOG artifact correction. No repeated filtering or unsupported artifact-removal claim. See Koelstra et al. https://doi.org/10.1109/T-AFFC.2011.15 and https://pmc.ncbi.nlm.nih.gov/articles/PMC8309592/. Channel and label order should be checked against the authorized release documentation before empirical use.

## Local execution
```sh
python -m pip install -r requirements-research.txt
python -m unittest discover -s tests -v
python -m neurofusion.deap --input data/local/data_preprocessed_python --output artifacts/deap-v1 --trusted-official-pickle
python -m neurofusion.splits --input artifacts/deap-v1/trials.csv --output artifacts/deap-v1/splits.json --folds 5 --seed 42
```

Pickle can execute arbitrary code. Only use verified official files from a trusted source in an isolated environment; never unpickle an unsolicited file. The explicit flag is an acknowledgement, not a sandbox. Output must be a new directory. A missing manifest marks an incomplete run. Partial-cohort mode is development only. No raw data is copied into output.

## Features
Trial-level 152-dimensional representation: four log spectral powers per EEG channel (theta [4,8), alpha [8,13), beta [13,30), gamma [30,45) Hz) using Welch 2-second Hann windows with 50% overlap; mean change from prestimulus baseline, standard deviation, and mean absolute adjacent difference for each peripheral channel. Mean subtraction is not spectral baseline normalization; constant detrending already removes offsets in EEG power estimation. No across-subject fitted preprocessing. Nonfinite or nearly flat channels are flagged and represented by NaN, not silently imputed. Flat fraction is a preliminary quality proxy, not a validated artifact detector. Amplitude clipping, motion/noise detection and validated reliability scoring remain future work.

Ratings stay distinct from features. Valence and arousal binary targets use >5 as high. Feature scaling and imputation must be fitted on each training fold only. This pipeline is retrospective trial-level analysis, not a real-time affect estimator. No gaze, direct brain activation or clinical interpretation claims.

## Evidence status
Eight synthetic unit tests target dimensions, spectral behavior, baseline correction, corrupt channels, schema, trust gate, cohort completeness and local end-to-end output. Synthetic checks are software evidence only. Real data, actual participant counts, distribution analysis, and model metrics remain pending. Phase 2 is not empirically complete until authorized release ingestion and data audit succeed.
