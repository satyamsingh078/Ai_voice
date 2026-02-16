#!/usr/bin/env python3
"""
STEP 2: Train a voice detection classifier.

Usage:
    python train_model.py --input features.csv --output voice_model.pkl

This trains a RandomForest + calibrated probability model on the
extracted features and saves it for use by the API.

Minimum recommended: 20+ human + 20+ AI samples.
Best results with: 100+ of each.
"""

import os
import sys
import pickle
import argparse
import warnings
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")


# Same column order as collect_features.py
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


def load_csv(path):
    """Load features CSV into X (numpy array) and y (labels)."""
    import csv

    # Check if file exists
    if not os.path.exists(path):
        print(f"ERROR: File '{path}' not found!")
        print(f"Please run: python collect_features.py --output {path}")
        sys.exit(1)

    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        print("ERROR: CSV is empty!")
        sys.exit(1)

    X = []
    y = []
    for row in rows:
        feature_vec = []
        for col in FEATURE_COLUMNS:
            val = row.get(col, "0")
            try:
                feature_vec.append(float(val))
            except (ValueError, TypeError):
                feature_vec.append(0.0)
        X.append(feature_vec)
        y.append(1 if row["label"] == "AI_GENERATED" else 0)

    return np.array(X), np.array(y)


def plot_training_results(y_true, y_pred, y_prob, cv_scores=None, feature_importances=None, output_dir="plots"):
    """Generate and save visualization plots."""
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
    
    # Set style
    sns.set_style("whitegrid")
    
    # 1. Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['HUMAN', 'AI_GENERATED'],
                yticklabels=['HUMAN', 'AI_GENERATED'])
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/confusion_matrix.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/confusion_matrix.png")
    plt.close()
    
    # 2. ROC Curve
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
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/roc_curve.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/roc_curve.png")
    plt.close()
    
    # 3. Precision-Recall Curve
    plt.figure(figsize=(8, 6))
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)
    
    plt.plot(recall, precision, color='green', lw=2, 
             label=f'PR curve (AUC = {pr_auc:.3f})')
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=16, fontweight='bold')
    plt.legend(loc="lower left", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/precision_recall_curve.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/precision_recall_curve.png")
    plt.close()
    
    # 4. Prediction Distribution
    plt.figure(figsize=(10, 6))
    human_probs = y_prob[y_true == 0]
    ai_probs = y_prob[y_true == 1]
    
    plt.hist(human_probs, bins=30, alpha=0.6, label='Human', color='blue', edgecolor='black')
    plt.hist(ai_probs, bins=30, alpha=0.6, label='AI Generated', color='red', edgecolor='black')
    plt.xlabel('Predicted Probability (AI)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Prediction Probability Distribution', fontsize=16, fontweight='bold')
    plt.legend(fontsize=11)
    plt.axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='Decision Threshold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/probability_distribution.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/probability_distribution.png")
    plt.close()
    
    # 5. Cross-Validation Scores (if available)
    if cv_scores is not None and len(cv_scores) > 0:
        plt.figure(figsize=(10, 6))
        folds = range(1, len(cv_scores) + 1)
        plt.bar(folds, cv_scores, color='skyblue', edgecolor='black', alpha=0.7)
        plt.axhline(y=np.mean(cv_scores), color='red', linestyle='--', 
                   linewidth=2, label=f'Mean = {np.mean(cv_scores):.3f}')
        plt.xlabel('Fold Number', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.title('Cross-Validation Accuracy per Fold', fontsize=16, fontweight='bold')
        plt.ylim([0, 1.05])
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/cv_scores.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_dir}/cv_scores.png")
        plt.close()
    
    # 6. Feature Importance (if available)
    if feature_importances is not None:
        # Top 15 features
        top_n = 15
        indices = np.argsort(feature_importances)[::-1][:top_n]
        top_features = [FEATURE_COLUMNS[i] for i in indices]
        top_importances = feature_importances[indices]
        
        plt.figure(figsize=(12, 8))
        colors = plt.cm.viridis(np.linspace(0, 1, top_n))
        bars = plt.barh(range(top_n), top_importances, color=colors, edgecolor='black')
        plt.yticks(range(top_n), top_features, fontsize=10)
        plt.xlabel('Importance Score', fontsize=12)
        plt.title(f'Top {top_n} Most Important Features', fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/feature_importance.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_dir}/feature_importance.png")
        plt.close()
    
    # 7. Performance Metrics Summary
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    values = [accuracy, precision, recall, f1]
    
    plt.figure(figsize=(10, 6))
    colors_metrics = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']
    bars = plt.bar(metrics, values, color=colors_metrics, edgecolor='black', alpha=0.8)
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, values)):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{val:.3f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.ylim([0, 1.1])
    plt.ylabel('Score', fontsize=12)
    plt.title('Model Performance Metrics', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/performance_metrics.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/performance_metrics.png")
    plt.close()
    
    print(f"\n{'='*60}")
    print(f"All plots saved to '{output_dir}/' directory")
    print(f"{'='*60}")


def train_model(input_csv, output_path, plot_results=True):
    """Train classifier and save."""

    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import classification_report, accuracy_score, f1_score

    print(f"\n{'='*60}")
    print(f"TRAINING VOICE DETECTION MODEL")
    print(f"{'='*60}")
    print(f"Loading data from {input_csv}...")
    X, y = load_csv(input_csv)

    n_human = np.sum(y == 0)
    n_ai = np.sum(y == 1)
    print(f"\nDataset Summary:")
    print(f"  Total samples: {len(y)}")
    print(f"  Human samples: {n_human}")
    print(f"  AI samples: {n_ai}")
    print(f"  Class balance: {n_human}/{n_ai} = {n_human/max(n_ai,1):.2f}")

    if n_human < 5 or n_ai < 5:
        print("\n⚠️  WARNING: Very few samples! Need at least 20+ of each for reliable results.")
        if n_human < 2 or n_ai < 2:
            print("❌ ERROR: Need at least 2 samples per class. Collect more data.")
            sys.exit(1)

    # ---- Handle NaN/Inf ----
    X = np.nan_to_num(X, nan=0.0, posinf=100.0, neginf=-100.0)

    # ---- Build pipeline: Scale -> RandomForest -> Calibrate ----
    print(f"\n{'='*60}")
    print("Training RandomForest model...")
    print(f"{'='*60}")

    # RandomForest: robust, handles mixed feature types well
    base_rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=3,
        min_samples_split=5,
        class_weight="balanced",  # handles class imbalance
        random_state=42,
        n_jobs=-1,
    )

    # Use scaling + RF as primary
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", base_rf),
    ])

    # ---- Cross-validation ----
    n_splits = min(5, min(n_human, n_ai))
    cv_scores = None
    
    if n_splits >= 2:
        print(f"\nRunning {n_splits}-fold cross-validation...")
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy')
        print(f"  Accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
        print(f"  Per-fold: {[f'{s:.3f}' for s in cv_scores]}")

        f1_scores = cross_val_score(pipeline, X, y, cv=cv, scoring='f1')
        print(f"  F1 Score: {f1_scores.mean():.3f} (+/- {f1_scores.std():.3f})")
    else:
        print("⚠️  Too few samples for cross-validation. Training on all data.")

    # ---- Train on full data ----
    print("\nTraining on full dataset...")
    pipeline.fit(X, y)

    # ---- Calibrate probabilities ----
    if len(y) >= 10:
        print("\nCalibrating probabilities...")
        cal_cv = min(3, n_splits) if n_splits >= 2 else 2
        calibrated = CalibratedClassifierCV(pipeline, cv=cal_cv, method='isotonic')
        calibrated.fit(X, y)
        final_model = calibrated
        print("✓ Probability calibration complete")
    else:
        final_model = pipeline
        print("⚠️  Skipping calibration (too few samples)")

    # ---- Train predictions ----
    y_pred = final_model.predict(X)
    y_prob = final_model.predict_proba(X)[:, 1]

    # ---- Calculate metrics ----
    train_accuracy = accuracy_score(y, y_pred)
    train_f1 = f1_score(y, y_pred)

    print(f"\n{'='*60}")
    print("Training Set Performance:")
    print(f"{'='*60}")
    print(f"Accuracy: {train_accuracy:.3f}")
    print(f"F1 Score: {train_f1:.3f}")
    print(f"\nDetailed Classification Report:")
    print(classification_report(
        y, y_pred,
        target_names=["HUMAN", "AI_GENERATED"],
        digits=3
    ))

    # ---- Feature importance ----
    feature_importances = None
    try:
        rf = pipeline.named_steps["clf"]
        feature_importances = rf.feature_importances_
        sorted_idx = np.argsort(feature_importances)[::-1]
        print(f"\n{'='*60}")
        print("Top 10 Most Important Features:")
        print(f"{'='*60}")
        for rank, idx in enumerate(sorted_idx[:10]):
            print(f"  {rank+1:2d}. {FEATURE_COLUMNS[idx]:35s} {feature_importances[idx]:.4f}")
    except Exception as e:
        print(f"Could not extract feature importance: {e}")

    # ---- Generate plots ----
    if plot_results:
        print(f"\n{'='*60}")
        print("Generating visualization plots...")
        print(f"{'='*60}")
        plot_training_results(y, y_pred, y_prob, cv_scores, feature_importances)

    # ---- Save model ----
    model_data = {
        "model": final_model,
        "feature_columns": FEATURE_COLUMNS,
        "n_train_samples": len(y),
        "n_human": int(n_human),
        "n_ai": int(n_ai),
        "cv_accuracy": float(cv_scores.mean()) if cv_scores is not None and n_splits >= 2 else None,
        "train_accuracy": float(train_accuracy),
        "train_f1": float(train_f1),
    }

    with open(output_path, 'wb') as f:
        pickle.dump(model_data, f)

    size_kb = os.path.getsize(output_path) / 1024
    print(f"\n{'='*60}")
    print("✓ Model Training Complete!")
    print(f"{'='*60}")
    print(f"Model saved to: {output_path}")
    print(f"Model size: {size_kb:.1f} KB")
    print(f"Training samples: {len(y)} ({n_human} human, {n_ai} AI)")
    print(f"Training Accuracy: {train_accuracy:.3f}")
    print(f"Training F1 Score: {train_f1:.3f}")
    if cv_scores is not None:
        print(f"Cross-validation accuracy: {cv_scores.mean():.3f}")
    print(f"\n{'='*60}")
    print("Next Steps:")
    print(f"{'='*60}")
    print(f"1. Review the plots in 'plots/' directory")
    print(f"2. Copy {output_path} to your API server directory")
    print(f"3. The API will auto-detect and use it for acoustic scoring")
    print(f"4. Test the model with new audio files")
    print(f"{'='*60}\n")


def train_ensemble(input_csv, output_path, plot_results=True):
    """Train an ensemble of RF + GB for better accuracy."""

    from sklearn.ensemble import (
        RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
    )
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import classification_report, accuracy_score, f1_score

    print(f"\n{'='*60}")
    print(f"TRAINING ENSEMBLE MODEL (RF + GradientBoosting)")
    print(f"{'='*60}")
    print(f"Loading data from {input_csv}...")
    X, y = load_csv(input_csv)
    X = np.nan_to_num(X, nan=0.0, posinf=100.0, neginf=-100.0)

    n_human = np.sum(y == 0)
    n_ai = np.sum(y == 1)
    print(f"\nDataset Summary:")
    print(f"  Total samples: {len(y)} ({n_human} human, {n_ai} AI)")

    if len(y) < 20:
        print("\n⚠️  Not enough data for ensemble. Using single model instead.")
        train_model(input_csv, output_path, plot_results)
        return

    # Ensemble: RF + GradientBoosting
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=3,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    gb = GradientBoostingClassifier(
        n_estimators=150, max_depth=5, learning_rate=0.1,
        min_samples_leaf=3, subsample=0.8, random_state=42
    )

    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("gb", gb)],
        voting="soft",
        weights=[1, 1],
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", ensemble),
    ])

    # Cross-validation
    n_splits = min(5, min(n_human, n_ai))
    cv_scores = None
    
    if n_splits >= 2:
        print(f"\nRunning {n_splits}-fold cross-validation...")
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy')
        print(f"Ensemble CV accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

    # Train full
    print("\nTraining ensemble on full dataset...")
    pipeline.fit(X, y)

    # Calibrate
    if len(y) >= 10:
        print("Calibrating probabilities...")
        cal_cv = min(3, n_splits) if n_splits >= 2 else 2
        calibrated = CalibratedClassifierCV(pipeline, cv=cal_cv, method='isotonic')
        calibrated.fit(X, y)
        final_model = calibrated
    else:
        final_model = pipeline

    y_pred = final_model.predict(X)
    y_prob = final_model.predict_proba(X)[:, 1]
    
    train_accuracy = accuracy_score(y, y_pred)
    train_f1 = f1_score(y, y_pred)

    print(f"\n{'='*60}")
    print("Training Performance:")
    print(f"{'='*60}")
    print(f"Accuracy: {train_accuracy:.3f}")
    print(f"F1 Score: {train_f1:.3f}")
    print(f"\nDetailed Report:")
    print(classification_report(y, y_pred, target_names=["HUMAN", "AI_GENERATED"], digits=3))

    # Generate plots
    if plot_results:
        print(f"\n{'='*60}")
        print("Generating visualization plots...")
        print(f"{'='*60}")
        # Note: Ensemble doesn't have feature_importances directly
        plot_training_results(y, y_pred, y_prob, cv_scores, feature_importances=None)

    model_data = {
        "model": final_model,
        "feature_columns": FEATURE_COLUMNS,
        "n_train_samples": len(y),
        "n_human": int(n_human),
        "n_ai": int(n_ai),
        "cv_accuracy": float(cv_scores.mean()) if cv_scores is not None and n_splits >= 2 else None,
        "train_accuracy": float(train_accuracy),
        "train_f1": float(train_f1),
    }

    with open(output_path, 'wb') as f:
        pickle.dump(model_data, f)

    size_kb = os.path.getsize(output_path) / 1024
    print(f"\n{'='*60}")
    print("✓ Ensemble Model Training Complete!")
    print(f"{'='*60}")
    print(f"Model saved to: {output_path} ({size_kb:.1f} KB)")
    print(f"Training Accuracy: {train_accuracy:.3f}")
    print(f"Training F1 Score: {train_f1:.3f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train voice detection model")
    parser.add_argument("--input", default="features.csv", help="Input features CSV")
    parser.add_argument("--output", default="voice_model.pkl", help="Output model file")
    parser.add_argument("--ensemble", action="store_true", help="Use ensemble (RF+GB)")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating plots")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"\n❌ ERROR: Input file '{args.input}' not found!")
        print(f"\nPlease run feature extraction first:")
        print(f"  python collect_features.py --data_dir ./data --output {args.input}")
        sys.exit(1)

    plot_results = not args.no_plots

    if args.ensemble:
        train_ensemble(args.input, args.output, plot_results)
    else:
        train_model(args.input, args.output, plot_results)