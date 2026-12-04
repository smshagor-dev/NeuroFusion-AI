"""Local-only DEAP preprocessed data adapter and deterministic trial features."""
import argparse
import hashlib
import json
import pickle
import re
from pathlib import Path

import numpy as np
from scipy.signal import welch

FS = 128
BASELINE = 3 * FS
STIMULUS = 60 * FS
BANDS = ((4, 8), (8, 13), (13, 30), (30, 45))
PERIPHERAL = ("eog_vertical", "eog_horizontal", "emg_zygomaticus",
              "emg_trapezius", "gsr", "respiration", "bvp", "temperature")
FEATURE_NAMES = tuple(
    f"eeg_{ch:02d}_{name}" for ch in range(1, 33)
    for name in ("log_theta", "log_alpha", "log_beta", "log_gamma")
) + tuple(f"{ch}_{stat}" for ch in PERIPHERAL
          for stat in ("mean_change", "std", "mean_abs_diff"))


def validate_subject(data, labels):
    data = np.asarray(data, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if data.shape != (40, 40, BASELINE + STIMULUS):
        raise ValueError(f"unexpected DEAP signal shape: {data.shape}")
    if labels.shape != (40, 4):
        raise ValueError("expected 40 trials and four rating columns")
    if not np.isfinite(labels).all() or np.any((labels < 1) | (labels > 9)):
        raise ValueError("ratings must be finite and in [1, 9]")
    return data, labels


def extract_trial(trial):
    """Return one feature vector and independent channel-quality descriptors.

    No learned statistics or labels are used. Invalid channels produce NaNs
    and a false mask; future fold-local preprocessing handles missing values.
    """
    trial = np.asarray(trial, dtype=np.float64)
    if trial.shape != (40, BASELINE + STIMULUS):
        raise ValueError("invalid trial shape")
    baseline, stimulus = trial[:, :BASELINE], trial[:, BASELINE:]
    valid = np.isfinite(trial).all(axis=1)
    flat_fraction = np.mean(np.diff(stimulus, axis=1) == 0, axis=1)
    valid &= flat_fraction < 0.99
    features = np.full(len(FEATURE_NAMES), np.nan)
    for ch in range(40):
        if not valid[ch]:
            continue
        corrected = stimulus[ch] - np.mean(baseline[ch])
        if ch < 32:
            freq, psd = welch(corrected, fs=FS, nperseg=256,
                              noverlap=128, detrend="constant")
            values = [np.log(max(float(np.sum(psd[(freq >= lo) &
                        (freq < hi)]) * (freq[1] - freq[0])), 1e-20))
                      for lo, hi in BANDS]
            features[ch*4:ch*4+4] = values
        else:
            offset = 128 + (ch-32)*3
            features[offset:offset+3] = [np.mean(corrected), np.std(corrected),
                                        np.mean(np.abs(np.diff(corrected)))]
    # Extreme finite inputs can overflow numerical features. Fail closed.
    for ch in range(40):
        start, width = (4*ch, 4) if ch < 32 else (128+3*(ch-32), 3)
        if not np.isfinite(features[start:start+width]).all():
            valid[ch] = False
            features[start:start+width] = np.nan
    return features, valid, flat_fraction


def load_subject(path, trusted_pickle=False):
    """Pickle executes code; accept only authorized, verified official files."""
    path = Path(path)
    if not re.fullmatch(r"s(?:0[1-9]|[12][0-9]|3[012])\.dat", path.name):
        raise ValueError("expected official participant filename s01.dat–s32.dat")
    if not trusted_pickle:
        raise ValueError("explicit trusted official pickle acknowledgement required")
    raw = path.read_bytes()
    obj = pickle.loads(raw, encoding="latin1")
    data, labels = validate_subject(obj["data"], obj["labels"])
    return data, labels, hashlib.sha256(raw).hexdigest()


def run(input_dir, output_dir, trusted_pickle=False, allow_partial=False):
    """Process one participant at a time; refuse existing output directories."""
    if not trusted_pickle:
        raise ValueError("explicit trusted official pickle acknowledgement required")
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    expected = [input_dir / f"s{i:02d}.dat" for i in range(1, 33)]
    present = [p for p in expected if p.is_file()]
    if not present or (len(present) != 32 and not allow_partial):
        raise ValueError(f"found {len(present)}/32 expected participant files")
    output_dir.mkdir(parents=True, exist_ok=False)
    sources, rows = [], []
    all_features, all_valid, all_flat, all_ratings = [], [], [], []
    for path in present:
        data, ratings, digest = load_subject(path, trusted_pickle)
        sources.append({"participant_id": path.stem, "sha256": digest})
        for i, trial in enumerate(data):
            features, valid, flat = extract_trial(trial)
            rows.append((path.stem, f"{i+1:02d}"))
            all_features.append(features)
            all_valid.append(valid)
            all_flat.append(flat)
            all_ratings.append(ratings[i])
    ratings = np.asarray(all_ratings)
    np.savez_compressed(output_dir / "features.npz",
                        features=np.asarray(all_features),
                        channel_valid=np.asarray(all_valid),
                        flat_fraction=np.asarray(all_flat),
                        ratings=ratings,
                        targets=(ratings[:, :2] > 5).astype(np.int8),
                        feature_names=np.asarray(FEATURE_NAMES),
                        participant_id=np.asarray([r[0] for r in rows]),
                        trial_id=np.asarray([r[1] for r in rows]))
    import csv
    with (output_dir / "trials.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "participant_id", "trial_id"])
        writer.writerows(("deap", *row) for row in rows)
    manifest = {"schema_version": 1, "dataset": "deap_preprocessed_python",
                "sources": sources, "complete": len(present) == 32,
                "participants": len(present), "trials": len(rows),
                "feature_count": len(FEATURE_NAMES), "fs_hz": FS,
                "baseline_samples": BASELINE, "stimulus_samples": STIMULUS,
                "rating_columns": ["valence", "arousal", "dominance", "liking"],
                "target_rule": "rating > 5",
                "invalid_channel_count": int(np.count_nonzero(~np.asarray(all_valid))),
                "features_sha256": hashlib.sha256((output_dir / "features.npz").read_bytes()).hexdigest(),
                "trials_sha256": hashlib.sha256((output_dir / "trials.csv").read_bytes()).hexdigest()}
    # Manifest written last: its presence marks a completed run.
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n",
                                               encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trusted-official-pickle", action="store_true")
    parser.add_argument("--allow-partial", action="store_true",
                        help="development only; not full-cohort evidence")
    args = parser.parse_args()
    manifest = run(args.input, args.output, args.trusted_official_pickle,
                   args.allow_partial)
    print(json.dumps({k: manifest[k] for k in ("participants", "trials", "complete")}))


if __name__ == "__main__":
    main()
