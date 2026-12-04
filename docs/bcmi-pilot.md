# Exploratory public-data pilot (Phase 11)
The restricted DEAP primary experiment is unchanged. OpenNeuro ds002722 v1.0.1, DOI 10.18112/openneuro.ds002722.v1.0.1, provides a publicly accessible calibration dataset (Daly et al., Scientific Data 2020, https://doi.org/10.1038/s41597-020-0507-6). The repository dataset_description declares CC0; its README requests attribution under CC BY 4.0, so retain full attribution and do not redistribute recordings. Metadata pinned to e171dcd1ccfde6fd341f0d8c096703f7e65106b0; signal bytes fetched from public OpenNeuro S3 and hashed, not independently release-verified. No credentials or restricted data.

Run 1 only of all 19 listed participants; expected 18 trial onsets per subject (342 trials). A fixed 18-second segment starting one second after each annotated onset is extracted; no stimulus category or target channel enters the features or target labels. Self-report channels VA1 and VA2 have documented 0–9 physical scale, midpoint 4.5; verify actual EDF units/range and abort on mismatch. Use 32 EEG channels, log band powers and two peripheral channels (GSR, ECG), three simple statistics each. Not the DEAP 63-second preprocessing contract. No physiological artifact correction beyond finite/flat checks; raw EEG acquisition artifacts remain a limitation.

Five seeded participant folds; four inner folds and separate calibration groups; same six fusion methods and 34 feature-level perturbations. Reliability fractions calculated per available feature in the two different views. Six exploratory participant-paired Brier contrasts, Holm family six. Matched coverage is descriptive, exact common count with expected uniform tie breaking, not a held-out threshold deployment claim. Midpoint sensitivity refits after excluding exactly 4.5 mean ratings; may be small since continuous averages. Raw data removed after each participant; aggregate metrics only retained as a private Actions artifact. Download and extraction must succeed for all 19 before any result is reported. This pilot is a separately defined exploratory study, not a substitute for the DEAP primary experiment or cross-dataset transfer validation.

```sh
python -m pip install -r requirements-public-data.txt
python -m neurofusion.bcmi_pilot --output artifacts/bcmi-pilot
```

Record outcome of real-data execution, including failures; do not describe the planned 408 cells as completed before the aggregate artifact exists.

## EDF metadata compatibility
The first public run downloaded the recording but failed because the EDF reader rejected the recording start date. A deterministic compatibility step now replaces invalid fixed-width EDF date/time fields in the temporary local copy only, using an arbitrary valid placeholder. Original file digest is recorded before modification and normalized field names are recorded. No signal bytes, event offsets, rating values or valid metadata are altered. The replacement is not an acquisition timestamp and must not be used as evidence. Other EDF parse errors still fail closed.
