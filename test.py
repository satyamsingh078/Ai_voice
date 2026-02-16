#!/usr/bin/env python3
"""
STEP 3: Test the trained voice detection model.

Usage:
    python test.py --model voice_model.pkl --test_dir ./test_data --output test_results.txt

This script tests the trained model on new audio files and generates
a detailed test report with predictions, probabilities, and performance metrics.
"""

import os
import sys
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from glob import glob
import csv


# Same feature extraction function as collect_features.py
def extract_features(audio_path):
    """
    Extract all acoustic features from a single audio file.
    Returns a dict of features or None on error.
    """
    import librosa
    import traceback
    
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
        return None


def load_model(model_path):
    """Load the trained model."""
    if not os.path.exists(model_path):
        print(f"❌ ERROR: Model file '{model_path}' not found!")
        print(f"Please train a model first using: python train_model.py")
        sys.exit(1)
    
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    return model_data


def test_model(model_path, test_dir, output_file="test_results.txt", plot_results=True, debug=False):
    """Test the model on test data and generate results."""
    
    print(f"\n{'='*60}")
    print("TESTING VOICE DETECTION MODEL")
    print(f"{'='*60}")
    
    # Load model
    print(f"\nLoading model from {model_path}...")
    model_data = load_model(model_path)
    model = model_data["model"]
    feature_columns = model_data["feature_columns"]
    
    print(f"✓ Model loaded successfully")
    print(f"  Training samples: {model_data['n_train_samples']}")
    print(f"  Human: {model_data['n_human']}, AI: {model_data['n_ai']}")
    if model_data.get('cv_accuracy'):
        print(f"  Training CV Accuracy: {model_data['cv_accuracy']:.3f}")
    
    # DEBUG: Show model info
    if debug:
        print(f"\n🔍 DEBUG INFO:")
        print(f"  Model type: {type(model)}")
        print(f"  Feature columns: {len(feature_columns)}")
        print(f"  First 5 features: {feature_columns[:5]}")
    
    # Find test files
    ai_dir = os.path.join(test_dir, "Ai")
    human_dir = os.path.join(test_dir, "Human")
    
    if not os.path.isdir(ai_dir) and not os.path.isdir(human_dir):
        print(f"\n❌ ERROR: Test directories not found!")
        print(f"Expected structure:")
        print(f"  {test_dir}/")
        print(f"    ├── Ai/")
        print(f"    └── Human/")
        sys.exit(1)
    
    AUDIO_EXTS = {'.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aac', '.opus', '.webm'}
    
    results = []
    y_true = []
    y_pred = []
    y_prob = []
    
    language_stats = {}
    
    # Test AI files
    if os.path.isdir(ai_dir):
        print(f"\n{'='*60}")
        print("Testing AI-generated audio files...")
        print(f"{'='*60}")
        
        ai_subdirs = [d for d in os.listdir(ai_dir) if os.path.isdir(os.path.join(ai_dir, d))]
        
        for subdir in ai_subdirs:
            subdir_path = os.path.join(ai_dir, subdir)
            
            ai_files = []
            for root, dirs, files in os.walk(subdir_path):
                for file in files:
                    if os.path.splitext(file)[1].lower() in AUDIO_EXTS:
                        ai_files.append(os.path.join(root, file))
            
            if not ai_files:
                continue
            
            print(f"\n  📁 {subdir}: {len(ai_files)} files")
            
            if subdir not in language_stats:
                language_stats[subdir] = {'ai_correct': 0, 'ai_total': 0, 'human_correct': 0, 'human_total': 0}
            
            for i, fpath in enumerate(ai_files):
                fname = os.path.basename(fpath)
                
                # Show only first file in debug mode
                if debug and i == 0:
                    print(f"\n🔍 DEBUG: Testing first AI file from {subdir}")
                    print(f"    File: {fname}")
                
                if not debug or i < 2:  # Show first 2 in non-debug
                    print(f"    [{i+1}/{len(ai_files)}] {fname}...", end=" ", flush=True)
                
                feat = extract_features(fpath)
                if feat is None:
                    if not debug or i < 2:
                        print("SKIPPED")
                    continue
                
                # Build feature vector
                feature_vec = [feat.get(col, 0.0) for col in feature_columns]
                feature_vec = np.array(feature_vec).reshape(1, -1)
                feature_vec = np.nan_to_num(feature_vec, nan=0.0, posinf=100.0, neginf=-100.0)
                
                # DEBUG: Show feature vector stats
                if debug and i == 0:
                    print(f"\n    Feature vector shape: {feature_vec.shape}")
                    print(f"    Feature vector mean: {np.mean(feature_vec):.4f}")
                    print(f"    Feature vector std: {np.std(feature_vec):.4f}")
                    print(f"    Feature vector min/max: {np.min(feature_vec):.4f} / {np.max(feature_vec):.4f}")
                
                # Predict
                pred = model.predict(feature_vec)[0]
                prob = model.predict_proba(feature_vec)[0]
                
                # DEBUG: Show prediction details
                if debug and i == 0:
                    print(f"    Raw prediction: {pred}")
                    print(f"    Probabilities: Human={prob[0]:.4f}, AI={prob[1]:.4f}")
                    print(f"    Class labels: {model.classes_ if hasattr(model, 'classes_') else 'N/A'}")
                
                y_true.append(1)  # True label: AI
                y_pred.append(pred)
                y_prob.append(prob[1])
                
                pred_label = "AI_GENERATED" if pred == 1 else "HUMAN"
                confidence = prob[1] if pred == 1 else prob[0]
                
                is_correct = pred == 1
                language_stats[subdir]['ai_total'] += 1
                if is_correct:
                    language_stats[subdir]['ai_correct'] += 1
                
                results.append({
                    'file': fname,
                    'language': subdir,
                    'true_label': 'AI_GENERATED',
                    'predicted_label': pred_label,
                    'confidence': confidence,
                    'prob_human': prob[0],
                    'prob_ai': prob[1],
                    'correct': is_correct
                })
                
                status = "✓" if is_correct else "✗"
                if not debug or i < 2:
                    print(f"{status} {pred_label} ({confidence:.3f})")
                elif i == 2:
                    print(f"    ... processing remaining {len(ai_files) - 2} files ...")
    
    # Test Human files
    if os.path.isdir(human_dir):
        print(f"\n{'='*60}")
        print("Testing Human audio files...")
        print(f"{'='*60}")
        
        human_subdirs = [d for d in os.listdir(human_dir) if os.path.isdir(os.path.join(human_dir, d))]
        
        for subdir in human_subdirs:
            subdir_path = os.path.join(human_dir, subdir)
            
            human_files = []
            for root, dirs, files in os.walk(subdir_path):
                for file in files:
                    if os.path.splitext(file)[1].lower() in AUDIO_EXTS:
                        human_files.append(os.path.join(root, file))
            
            if not human_files:
                continue
            
            print(f"\n  📁 {subdir}: {len(human_files)} files")
            
            if subdir not in language_stats:
                language_stats[subdir] = {'ai_correct': 0, 'ai_total': 0, 'human_correct': 0, 'human_total': 0}
            
            for i, fpath in enumerate(human_files):
                fname = os.path.basename(fpath)
                
                if debug and i == 0:
                    print(f"\n🔍 DEBUG: Testing first Human file from {subdir}")
                    print(f"    File: {fname}")
                
                if not debug or i < 2:
                    print(f"    [{i+1}/{len(human_files)}] {fname}...", end=" ", flush=True)
                
                feat = extract_features(fpath)
                if feat is None:
                    if not debug or i < 2:
                        print("SKIPPED")
                    continue
                
                feature_vec = [feat.get(col, 0.0) for col in feature_columns]
                feature_vec = np.array(feature_vec).reshape(1, -1)
                feature_vec = np.nan_to_num(feature_vec, nan=0.0, posinf=100.0, neginf=-100.0)
                
                if debug and i == 0:
                    print(f"\n    Feature vector shape: {feature_vec.shape}")
                    print(f"    Feature vector mean: {np.mean(feature_vec):.4f}")
                    print(f"    Feature vector std: {np.std(feature_vec):.4f}")
                
                pred = model.predict(feature_vec)[0]
                prob = model.predict_proba(feature_vec)[0]
                
                if debug and i == 0:
                    print(f"    Raw prediction: {pred}")
                    print(f"    Probabilities: Human={prob[0]:.4f}, AI={prob[1]:.4f}")
                
                y_true.append(0)  # True label: Human
                y_pred.append(pred)
                y_prob.append(prob[1])
                
                pred_label = "AI_GENERATED" if pred == 1 else "HUMAN"
                confidence = prob[1] if pred == 1 else prob[0]
                
                is_correct = pred == 0
                language_stats[subdir]['human_total'] += 1
                if is_correct:
                    language_stats[subdir]['human_correct'] += 1
                
                results.append({
                    'file': fname,
                    'language': subdir,
                    'true_label': 'HUMAN',
                    'predicted_label': pred_label,
                    'confidence': confidence,
                    'prob_human': prob[0],
                    'prob_ai': prob[1],
                    'correct': is_correct
                })
                
                status = "✓" if is_correct else "✗"
                if not debug or i < 2:
                    print(f"{status} {pred_label} ({confidence:.3f})")
                elif i == 2:
                    print(f"    ... processing remaining {len(human_files) - 2} files ...")
    
    # Calculate metrics
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, classification_report, roc_auc_score
    )
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)
    
    # DEBUG: Show prediction distribution
    if debug:
        print(f"\n🔍 DEBUG: Prediction Distribution")
        print(f"  y_true unique values: {np.unique(y_true, return_counts=True)}")
        print(f"  y_pred unique values: {np.unique(y_pred, return_counts=True)}")
        print(f"  AI predictions: {np.sum(y_pred == 1)} / {len(y_pred)}")
        print(f"  Human predictions: {np.sum(y_pred == 0)} / {len(y_pred)}")
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc_score = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0
    
    cm = confusion_matrix(y_true, y_pred)
    
    # Print summary
    print(f"\n{'='*60}")
    print("TEST RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"Total samples tested: {len(results)}")
    print(f"Correct predictions: {sum(r['correct'] for r in results)}")
    print(f"Incorrect predictions: {sum(not r['correct'] for r in results)}")
    print(f"\nPerformance Metrics:")
    print(f"  Accuracy:  {accuracy:.3f}")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall:    {recall:.3f}")
    print(f"  F1 Score:  {f1:.3f}")
    print(f"  AUC-ROC:   {auc_score:.3f}")
    
    print(f"\nConfusion Matrix:")
    print(f"                 Predicted")
    print(f"                 Human  AI")
    print(f"  Actual Human   {cm[0][0]:4d}   {cm[0][1]:4d}")
    print(f"         AI      {cm[1][0]:4d}   {cm[1][1]:4d}")
    
    # Print language-wise performance
    print(f"\n{'='*60}")
    print("PERFORMANCE BY LANGUAGE:")
    print(f"{'='*60}")
    for lang, stats in sorted(language_stats.items()):
        total = stats['ai_total'] + stats['human_total']
        correct = stats['ai_correct'] + stats['human_correct']
        lang_acc = correct / total if total > 0 else 0
        
        print(f"\n{lang}:")
        print(f"  Total samples: {total}")
        print(f"  Accuracy: {lang_acc:.3f} ({correct}/{total})")
        if stats['ai_total'] > 0:
            ai_acc = stats['ai_correct'] / stats['ai_total']
            print(f"  AI Detection: {ai_acc:.3f} ({stats['ai_correct']}/{stats['ai_total']})")
        if stats['human_total'] > 0:
            human_acc = stats['human_correct'] / stats['human_total']
            print(f"  Human Detection: {human_acc:.3f} ({stats['human_correct']}/{stats['human_total']})")
    
    print(f"\n{'='*60}")
    print("Detailed Classification Report:")
    print(f"{'='*60}")
    print(classification_report(y_true, y_pred, target_names=["HUMAN", "AI_GENERATED"], digits=3))
    
    # Save results to file
    with open(output_file, 'w') as f:
        f.write("="*60 + "\n")
        f.write("VOICE DETECTION MODEL - TEST RESULTS\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Model: {model_path}\n")
        f.write(f"Test Directory: {test_dir}\n")
        f.write(f"Total samples: {len(results)}\n\n")
        
        f.write("PERFORMANCE METRICS:\n")
        f.write(f"  Accuracy:  {accuracy:.3f}\n")
        f.write(f"  Precision: {precision:.3f}\n")
        f.write(f"  Recall:    {recall:.3f}\n")
        f.write(f"  F1 Score:  {f1:.3f}\n")
        f.write(f"  AUC-ROC:   {auc_score:.3f}\n\n")
        
        f.write("CONFUSION MATRIX:\n")
        f.write(f"                 Predicted\n")
        f.write(f"                 Human  AI\n")
        f.write(f"  Actual Human   {cm[0][0]:4d}   {cm[0][1]:4d}\n")
        f.write(f"         AI      {cm[1][0]:4d}   {cm[1][1]:4d}\n\n")
        
        f.write("="*60 + "\n")
        f.write("PERFORMANCE BY LANGUAGE:\n")
        f.write("="*60 + "\n\n")
        for lang, stats in sorted(language_stats.items()):
            total = stats['ai_total'] + stats['human_total']
            correct = stats['ai_correct'] + stats['human_correct']
            lang_acc = correct / total if total > 0 else 0
            
            f.write(f"{lang}:\n")
            f.write(f"  Total samples: {total}\n")
            f.write(f"  Accuracy: {lang_acc:.3f} ({correct}/{total})\n")
            if stats['ai_total'] > 0:
                ai_acc = stats['ai_correct'] / stats['ai_total']
                f.write(f"  AI Detection: {ai_acc:.3f} ({stats['ai_correct']}/{stats['ai_total']})\n")
            if stats['human_total'] > 0:
                human_acc = stats['human_correct'] / stats['human_total']
                f.write(f"  Human Detection: {human_acc:.3f} ({stats['human_correct']}/{stats['human_total']})\n")
            f.write("\n")
        
        f.write("="*60 + "\n")
        f.write("INDIVIDUAL PREDICTIONS:\n")
        f.write("="*60 + "\n\n")
        
        for r in results:
            status = "CORRECT" if r['correct'] else "WRONG"
            f.write(f"File: {r['file']}\n")
            f.write(f"  Language: {r['language']}\n")
            f.write(f"  True Label: {r['true_label']}\n")
            f.write(f"  Predicted:  {r['predicted_label']} ({r['confidence']:.3f} confidence)\n")
            f.write(f"  Probabilities: Human={r['prob_human']:.3f}, AI={r['prob_ai']:.3f}\n")
            f.write(f"  Status: {status}\n\n")
    
    print(f"\n✓ Detailed results saved to: {output_file}")
    
    # Save results to CSV
    csv_file = output_file.replace('.txt', '.csv')
    with open(csv_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['file', 'language', 'true_label', 'predicted_label', 
                                                'confidence', 'prob_human', 'prob_ai', 'correct'])
        writer.writeheader()
        writer.writerows(results)
    
    print(f"✓ CSV results saved to: {csv_file}")
    
    # Generate plots
    if plot_results and len(results) > 0:
        plot_test_results(y_true, y_pred, y_prob, results, language_stats)
    
    print(f"\n{'='*60}")
    print("Testing Complete!")
    print(f"{'='*60}\n")
    
    # DIAGNOSTIC MESSAGE
    if np.sum(y_pred == 1) == 0:
        print(f"\n⚠️  WARNING: Model predicted HUMAN for all samples!")
        print(f"This suggests the model may not be properly trained.")
        print(f"\nPossible solutions:")
        print(f"1. Check if features.csv was generated correctly from training data")
        print(f"2. Verify training data has both Human and AI samples")
        print(f"3. Re-train the model: python train_model.py --input features.csv")
        print(f"4. Run with --debug flag to see prediction details: python test.py --debug\n")


def plot_test_results(y_true, y_pred, y_prob, results, language_stats, output_dir="test_plots"):
    """Generate visualization plots for test results."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
    
    sns.set_style("whitegrid")
    
    print(f"\n{'='*60}")
    print("Generating test visualization plots...")
    print(f"{'='*60}")
    
    # 1. Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn', 
                xticklabels=['HUMAN', 'AI_GENERATED'],
                yticklabels=['HUMAN', 'AI_GENERATED'],
                cbar_kws={'label': 'Count'})
    plt.title('Test Set - Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/test_confusion_matrix.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/test_confusion_matrix.png")
    plt.close()
    
    # 2. ROC Curve
    if len(np.unique(y_true)) > 1:
        plt.figure(figsize=(8, 6))
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                 label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Test Set - ROC Curve', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right", fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/test_roc_curve.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_dir}/test_roc_curve.png")
        plt.close()
    
    # 3. Prediction Distribution
    plt.figure(figsize=(10, 6))
    human_probs = y_prob[y_true == 0]
    ai_probs = y_prob[y_true == 1]
    
    plt.hist(human_probs, bins=20, alpha=0.6, label='Human (True)', color='blue', edgecolor='black')
    plt.hist(ai_probs, bins=20, alpha=0.6, label='AI (True)', color='red', edgecolor='black')
    plt.xlabel('Predicted Probability (AI)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Test Set - Prediction Probability Distribution', fontsize=16, fontweight='bold')
    plt.legend(fontsize=11)
    plt.axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='Decision Threshold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/test_probability_distribution.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/test_probability_distribution.png")
    plt.close()
    
    # 4. Performance Metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    values = [accuracy, precision, recall, f1]
    
    plt.figure(figsize=(10, 6))
    colors_metrics = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']
    bars = plt.bar(metrics, values, color=colors_metrics, edgecolor='black', alpha=0.8)
    
    for i, (bar, val) in enumerate(zip(bars, values)):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{val:.3f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.ylim([0, 1.1])
    plt.ylabel('Score', fontsize=12)
    plt.title('Test Set - Performance Metrics', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/test_performance_metrics.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/test_performance_metrics.png")
    plt.close()
    
    # 5. Correct vs Incorrect Predictions
    correct_count = sum(r['correct'] for r in results)
    incorrect_count = len(results) - correct_count
    
    plt.figure(figsize=(8, 6))
    labels = ['Correct', 'Incorrect']
    sizes = [correct_count, incorrect_count]
    colors = ['#2ecc71', '#e74c3c']
    explode = (0.05, 0.05)
    
    plt.pie(sizes, explode=explode, labels=labels, colors=colors,
            autopct='%1.1f%%', shadow=True, startangle=90,
            textprops={'fontsize': 12, 'fontweight': 'bold'})
    plt.title(f'Test Set - Prediction Accuracy\n({correct_count} correct, {incorrect_count} incorrect)', 
              fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/test_accuracy_pie.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/test_accuracy_pie.png")
    plt.close()
    
    # 6. Performance by Language
    if language_stats:
        languages = sorted(language_stats.keys())
        accuracies = []
        
        for lang in languages:
            stats = language_stats[lang]
            total = stats['ai_total'] + stats['human_total']
            correct = stats['ai_correct'] + stats['human_correct']
            acc = correct / total if total > 0 else 0
            accuracies.append(acc)
        
        plt.figure(figsize=(12, 6))
        colors_lang = plt.cm.viridis(np.linspace(0, 1, len(languages)))
        bars = plt.bar(languages, accuracies, color=colors_lang, edgecolor='black', alpha=0.8)
        
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                    f'{acc:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.ylim([0, 1.1])
        plt.ylabel('Accuracy', fontsize=12)
        plt.xlabel('Language', fontsize=12)
        plt.title('Test Set - Accuracy by Language', fontsize=16, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/test_accuracy_by_language.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_dir}/test_accuracy_by_language.png")
        plt.close()
    
    print(f"\n{'='*60}")
    print(f"All test plots saved to '{output_dir}/' directory")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test trained voice detection model")
    parser.add_argument("--model", default="voice_model.pkl", help="Path to trained model file")
    parser.add_argument("--test_dir", default="./test_data", help="Path to test data directory")
    parser.add_argument("--output", default="test_results.txt", help="Output results file")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating plots")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode to see detailed prediction info")
    args = parser.parse_args()
    
    plot_results = not args.no_plots
    test_model(args.model, args.test_dir, args.output, plot_results, debug=args.debug)