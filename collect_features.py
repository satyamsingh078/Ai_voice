#!/usr/bin/env python3
"""
STEP 1: Collect features from labeled audio data.

Folder structure expected:
    data/
    ├── Human/
    │   ├── English/
    │   │   ├── audio1.mp3
    │   │   └── ...
    │   ├── Hindi/
    │   ├── Malayalam/
    │   └── Tamil/
    └── ai/
        ├── English-20260210T180240Z-1-001/
        │   ├── audio1.mp3
        │   └── ...
        ├── Hindi-20260210T180209Z-1-001/
        ├── Malayalam-20260210T180156Z-1-001/
        ├── Tamil-20260210T180146Z-1-001/
        └── Telugu-20260210T180137Z-1-001/

Usage:
    python collect_features.py --data_dir ./data --output features.csv

This extracts 35+ acoustic features from each audio file using
the same Librosa pipeline as the API, and saves them to a CSV
file for training.
"""

import os
import sys
import csv
import argparse
import traceback
import numpy as np
import librosa


# ---- Feature list (same order used in training & inference) ----
FEATURE_COLUMNS = [
    "pitch_mean", "pitch_std", "pitch_range", "voiced_fraction",
    "jitter", "pitch_autocorr",
    "rms_mean", "rms_std", "shimmer",
    "mfcc_temporal_consistency", "mfcc_temporal_consistency_std",
    "mfcc_total_variance",
    "delta_mfcc_std", "delta2_mfcc_mean_abs",
    "spectral_centroid_mean", "spectral_centroid_std",
    "spectral_centroid_transition_cov",
    "spectral_rolloff_mean",
    "spectral_flatness_mean", "spectral_flatness_std",
    "spectral_bandwidth_mean",
    "spectral_flux_mean", "spectral_flux_cov",
    "zcr_mean", "zcr_std",
    "hnr",
    "tempo", "onset_regularity",
    "pause_mean", "pause_std", "pause_regularity", "num_pauses",
    "energy_smoothness",
    "silence_floor_std", "silence_floor_uniformity",
    "breathing_ratio", "breathing_count",
    "band_energy_uniformity",
    "duration", "is_lossy_format",
]


def extract_features(audio_path):
    """
    Extract all acoustic features from a single audio file.
    Returns a dict of features or None on error.
    """
    try:
        y, sr = librosa.load(audio_path, sr=22050, mono=True)

        if len(y) < sr * 0.5:
            print(f"  SKIP (too short): {audio_path}")
            return None

        features = {}

        # ---- Metadata ----
        features["duration"] = float(len(y) / sr)
        ext = os.path.splitext(audio_path)[1].lower()
        features["is_lossy_format"] = 1.0 if ext in (
            '.mp3', '.aac', '.ogg', '.m4a', '.wma', '.opus'
        ) else 0.0

        # ---- 1. Pitch ----
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y, fmin=50, fmax=500, sr=sr
        )
        f0_valid = f0[~np.isnan(f0)] if f0 is not None else np.array([])

        if len(f0_valid) > 2:
            features["pitch_mean"] = float(np.mean(f0_valid))
            features["pitch_std"] = float(np.std(f0_valid))
            features["pitch_range"] = float(np.ptp(f0_valid))
            features["voiced_fraction"] = float(
                np.sum(~np.isnan(f0)) / len(f0)
            )
            pitch_diffs = np.abs(np.diff(f0_valid))
            features["jitter"] = float(
                np.mean(pitch_diffs) / np.mean(f0_valid)
            ) if np.mean(f0_valid) > 0 else 0.0

            if len(f0_valid) > 10:
                pitch_norm = (f0_valid - np.mean(f0_valid)) / (np.std(f0_valid) + 1e-8)
                autocorr = np.correlate(pitch_norm, pitch_norm, mode='full')
                autocorr = autocorr[len(autocorr) // 2:]
                autocorr = autocorr / (autocorr[0] + 1e-8)
                lag_end = min(6, len(autocorr))
                features["pitch_autocorr"] = float(np.mean(autocorr[1:lag_end]))
            else:
                features["pitch_autocorr"] = 0.5
        else:
            features.update({
                "pitch_mean": 0.0, "pitch_std": 0.0, "pitch_range": 0.0,
                "voiced_fraction": 0.0, "jitter": 0.0, "pitch_autocorr": 0.5,
            })

        # ---- 2. RMS / Shimmer ----
        rms = librosa.feature.rms(y=y)[0]
        features["rms_mean"] = float(np.mean(rms))
        features["rms_std"] = float(np.std(rms))
        if len(rms) > 1 and np.mean(rms) > 0:
            features["shimmer"] = float(
                np.mean(np.abs(np.diff(rms))) / np.mean(rms)
            )
        else:
            features["shimmer"] = 0.0

        # ---- 3. MFCC + Temporal Consistency ----
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        features["mfcc_total_variance"] = float(np.mean(np.std(mfccs, axis=1)))

        if mfccs.shape[1] > 5:
            frame_corrs = []
            for i in range(mfccs.shape[1] - 1):
                c = np.corrcoef(mfccs[:, i], mfccs[:, i + 1])[0, 1]
                if not np.isnan(c):
                    frame_corrs.append(c)
            if frame_corrs:
                features["mfcc_temporal_consistency"] = float(np.mean(frame_corrs))
                features["mfcc_temporal_consistency_std"] = float(np.std(frame_corrs))
            else:
                features["mfcc_temporal_consistency"] = 0.5
                features["mfcc_temporal_consistency_std"] = 0.3
        else:
            features["mfcc_temporal_consistency"] = 0.5
            features["mfcc_temporal_consistency_std"] = 0.3

        delta_mfcc = librosa.feature.delta(mfccs)
        delta2_mfcc = librosa.feature.delta(mfccs, order=2)
        features["delta_mfcc_std"] = float(np.mean(np.std(delta_mfcc, axis=1)))
        features["delta2_mfcc_mean_abs"] = float(np.mean(np.abs(delta2_mfcc)))

        # ---- 4. Spectral Features ----
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features["spectral_centroid_mean"] = float(np.mean(spectral_centroids))
        features["spectral_centroid_std"] = float(np.std(spectral_centroids))
        if len(spectral_centroids) > 2:
            sc_diffs = np.abs(np.diff(spectral_centroids))
            features["spectral_centroid_transition_cov"] = float(
                np.std(sc_diffs) / (np.mean(sc_diffs) + 1e-8)
            )
        else:
            features["spectral_centroid_transition_cov"] = 1.0

        features["spectral_rolloff_mean"] = float(
            np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)[0])
        )
        spectral_flatness = librosa.feature.spectral_flatness(y=y)[0]
        features["spectral_flatness_mean"] = float(np.mean(spectral_flatness))
        features["spectral_flatness_std"] = float(np.std(spectral_flatness))
        features["spectral_bandwidth_mean"] = float(
            np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)[0])
        )

        S = np.abs(librosa.stft(y))
        spectral_flux = np.sqrt(np.sum(np.diff(S, axis=1) ** 2, axis=0))
        if len(spectral_flux) > 1 and np.mean(spectral_flux) > 0:
            features["spectral_flux_mean"] = float(np.mean(spectral_flux))
            features["spectral_flux_cov"] = float(
                np.std(spectral_flux) / np.mean(spectral_flux)
            )
        else:
            features["spectral_flux_mean"] = 0.0
            features["spectral_flux_cov"] = 1.0

        # ---- 5. ZCR ----
        zcr = librosa.feature.zero_crossing_rate(y=y)[0]
        features["zcr_mean"] = float(np.mean(zcr))
        features["zcr_std"] = float(np.std(zcr))

        # ---- 6. HNR ----
        y_h, y_p = librosa.effects.hpss(y)
        h_e = np.sum(y_h ** 2)
        n_e = np.sum(y_p ** 2)
        features["hnr"] = float(10 * np.log10(h_e / n_e)) if n_e > 0 else 30.0

        # ---- 7. Tempo & Rhythm ----
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
        features["tempo"] = float(tempo[0]) if len(tempo) > 0 else 0.0
        onsets = librosa.onset.onset_detect(y=y, sr=sr, onset_envelope=onset_env)
        if len(onsets) > 2:
            oi = np.diff(onsets)
            features["onset_regularity"] = float(np.std(oi) / (np.mean(oi) + 1e-6))
        else:
            features["onset_regularity"] = 0.5

        # ---- 8. Pauses ----
        intervals = librosa.effects.split(y, top_db=30)
        if len(intervals) > 1:
            pd_list = [(intervals[i][0] - intervals[i-1][1]) / sr
                       for i in range(1, len(intervals))]
            features["pause_mean"] = float(np.mean(pd_list))
            features["pause_std"] = float(np.std(pd_list))
            features["pause_regularity"] = float(
                np.std(pd_list) / (np.mean(pd_list) + 1e-6)
            )
            features["num_pauses"] = len(pd_list)
        else:
            features.update({
                "pause_mean": 0.0, "pause_std": 0.0,
                "pause_regularity": 0.5, "num_pauses": 0,
            })

        # ---- 9. Energy smoothness ----
        if len(rms) > 3:
            rd = np.diff(rms)
            rd2 = np.diff(rd)
            features["energy_smoothness"] = float(np.std(rd2) / (np.std(rd) + 1e-8))
        else:
            features["energy_smoothness"] = 1.0

        # ---- 10. Silence floor ----
        silent_parts = []
        for i in range(len(intervals) - 1):
            gs, ge = intervals[i][1], intervals[i+1][0]
            if ge > gs:
                seg = y[gs:ge]
                if len(seg) > 0:
                    silent_parts.append(np.std(seg))
        if silent_parts:
            features["silence_floor_std"] = float(np.mean(silent_parts))
            features["silence_floor_uniformity"] = float(
                np.std(silent_parts) / (np.mean(silent_parts) + 1e-8)
            )
        else:
            features["silence_floor_std"] = 0.01
            features["silence_floor_uniformity"] = 1.0

        # ---- 11. Breathing ----
        breathing_candidates = 0
        total_gaps = max(len(intervals) - 1, 1)
        for i in range(len(intervals) - 1):
            gs, ge = intervals[i][1], intervals[i+1][0]
            gap_dur = (ge - gs) / sr
            if 0.15 < gap_dur < 0.8 and ge > gs:
                seg = y[gs:ge]
                seg_e = np.mean(seg ** 2)
                seg_zcr = np.mean(np.abs(np.diff(np.signbit(seg).astype(int))))
                if seg_e > 1e-6 and seg_zcr > 0.1:
                    breathing_candidates += 1
        features["breathing_ratio"] = float(breathing_candidates / total_gaps)
        features["breathing_count"] = breathing_candidates

        # ---- 12. Sub-band energy ----
        S_pow = np.abs(librosa.stft(y)) ** 2
        nf = S_pow.shape[0]
        bs = nf // 4
        be = [float(np.mean(S_pow[b*bs:(b+1)*bs])) for b in range(4)]
        te = sum(be) + 1e-8
        features["band_energy_uniformity"] = float(np.std([e/te for e in be]))

        return features

    except Exception as e:
        print(f"  ERROR: {audio_path}: {e}")
        traceback.print_exc()
        return None


def collect_from_directory(data_dir, output_csv):
    """Walk data/Human and data/ai directories, extract features, save CSV."""

    # Updated paths to match your folder structure
    human_dir = os.path.join(data_dir, "Human")
    ai_dir = os.path.join(data_dir, "ai")

    if not os.path.isdir(human_dir):
        print(f"ERROR: '{human_dir}' not found. Create data/Human/ with human audio files.")
        sys.exit(1)
    if not os.path.isdir(ai_dir):
        print(f"ERROR: '{ai_dir}' not found. Create data/ai/ with AI audio files.")
        sys.exit(1)

    AUDIO_EXTS = {'.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aac', '.opus', '.webm'}

    rows = []

    for label, folder in [("HUMAN", human_dir), ("AI_GENERATED", ai_dir)]:
        # Get all subdirectories (English, Hindi, Malayalam, Tamil, Telugu, etc.)
        subdirs = [d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))]
        
        print(f"\n{'='*50}")
        print(f"Processing {label}: Found {len(subdirs)} subdirectories in {folder}")
        print(f"{'='*50}")
        
        # Process each language subfolder
        for subdir in subdirs:
            subdir_path = os.path.join(folder, subdir)
            
            # Get all audio files in this subfolder
            files = sorted([
                f for f in os.listdir(subdir_path)
                if os.path.splitext(f)[1].lower() in AUDIO_EXTS
            ])
            
            print(f"\n  Subfolder: {subdir} ({len(files)} audio files)")
            
            # Process each audio file
            for i, fname in enumerate(files):
                fpath = os.path.join(subdir_path, fname)
                print(f"    [{i+1}/{len(files)}] {fname}...", end=" ", flush=True)

                feat = extract_features(fpath)
                if feat is None:
                    print("SKIPPED")
                    continue

                # Build row in consistent column order
                row = [feat.get(col, 0.0) for col in FEATURE_COLUMNS]
                row.append(label)
                rows.append(row)
                print(f"OK (dur={feat.get('duration',0):.1f}s)")

    # Write CSV
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(FEATURE_COLUMNS + ["label"])
        writer.writerows(rows)

    human_count = sum(1 for r in rows if r[-1] == "HUMAN")
    ai_count = sum(1 for r in rows if r[-1] == "AI_GENERATED")

    print(f"\n{'='*50}")
    print(f"DONE! Saved {len(rows)} samples to {output_csv}")
    print(f"  Human: {human_count}  |  AI: {ai_count}")
    print(f"{'='*50}")
    print(f"\nNext step: python train_model.py --input {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract features from labeled audio")
    parser.add_argument("--data_dir", default="./data",
                        help="Path to data folder with Human/ and ai/ subfolders")
    parser.add_argument("--output", default="features.csv",
                        help="Output CSV file path")
    args = parser.parse_args()

    collect_from_directory(args.data_dir, args.output)