import os
import base64
import tempfile
import time
import json
import pickle
import logging
from functools import wraps
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import librosa
from flask import Flask, request, jsonify
from dotenv import load_dotenv
import google.generativeai as genai

# ---------------- LOAD ENV ---------------- #

load_dotenv()

# ---------------- LOGGING ---------------- #

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------- CONFIG ---------------- #

API_KEY = os.getenv("API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    logger.warning("GEMINI_API_KEY not set")
if not API_KEY:
    logger.warning("API_KEY not set")

genai.configure(api_key=GEMINI_API_KEY)

SUPPORTED_LANGUAGES = ["Tamil", "English", "Hindi", "Malayalam", "Telugu"]

app = Flask(__name__)

# ---------------- ML MODEL FEATURE COLUMNS (must match training) ---- #

ML_FEATURE_COLUMNS = [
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


# ================================================================
#  LOAD TRAINED ML MODEL (if available)
# ================================================================

def load_ml_model():
    """Load trained model from voice_model.pkl if it exists."""
    model_paths = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "voice_detector_model5.pth"),
        "voice_detector_model5.pth",
        "/app/voice_model.pkl",
    ]
    for path in model_paths:
        if os.path.exists(path):
            try:
                with open(path, 'rb') as f:
                    data = pickle.load(f)
                model = data["model"]
                info = {
                    "n_train": data.get("n_train_samples", "?"),
                    "n_human": data.get("n_human", "?"),
                    "n_ai": data.get("n_ai", "?"),
                    "cv_accuracy": data.get("cv_accuracy"),
                }
                logger.info(
                    f"ML model loaded from {path} "
                    f"(trained on {info['n_train']} samples, "
                    f"CV accuracy: {info.get('cv_accuracy', 'N/A')})"
                )
                return model, info
            except Exception as e:
                logger.error(f"Failed to load model from {path}: {e}")
    logger.warning("No trained ML model found — using Gemini-primary mode")
    return None, None


ML_MODEL, ML_MODEL_INFO = load_ml_model()


# ================================================================
#  AUDIO FEATURE EXTRACTION
# ================================================================

class AudioFeatureAnalyzer:
    """
    Extracts 40 acoustic features for ML-based AI voice detection.
    
    v5: Features are fed into a trained RandomForest/Ensemble classifier
    instead of hand-tuned threshold rules. This eliminates the
    seesaw problem of hand-tuned thresholds.
    """

    def extract_features(self, audio_path):
        """Extract comprehensive acoustic features."""
        try:
            y, sr = librosa.load(audio_path, sr=22050, mono=True)

            if len(y) < sr * 0.5:
                return None, "Audio too short for analysis"

            features = {}

            # ---- Audio metadata ----
            duration = len(y) / sr
            features["duration"] = float(duration)

            ext = os.path.splitext(audio_path)[1].lower()
            is_lossy = ext in ('.mp3', '.aac', '.ogg', '.m4a', '.wma', '.opus')
            features["is_lossy_format"] = 1.0 if is_lossy else 0.0

            # ---- 1. Pitch Analysis ----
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
                features["pitch_mean"] = 0.0
                features["pitch_std"] = 0.0
                features["pitch_range"] = 0.0
                features["voiced_fraction"] = 0.0
                features["jitter"] = 0.0
                features["pitch_autocorr"] = 0.5

            # ---- 2. RMS Energy / Shimmer ----
            rms = librosa.feature.rms(y=y)[0]
            features["rms_mean"] = float(np.mean(rms))
            features["rms_std"] = float(np.std(rms))

            if len(rms) > 1 and np.mean(rms) > 0:
                amp_diffs = np.abs(np.diff(rms))
                features["shimmer"] = float(np.mean(amp_diffs) / np.mean(rms))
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

            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
            features["spectral_rolloff_mean"] = float(np.mean(spectral_rolloff))

            spectral_flatness = librosa.feature.spectral_flatness(y=y)[0]
            features["spectral_flatness_mean"] = float(np.mean(spectral_flatness))
            features["spectral_flatness_std"] = float(np.std(spectral_flatness))

            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
            features["spectral_bandwidth_mean"] = float(np.mean(spectral_bandwidth))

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
            y_harmonic, y_percussive = librosa.effects.hpss(y)
            harmonic_energy = np.sum(y_harmonic ** 2)
            noise_energy = np.sum(y_percussive ** 2)

            if noise_energy > 0:
                features["hnr"] = float(10 * np.log10(harmonic_energy / noise_energy))
            else:
                features["hnr"] = 30.0

            # ---- 7. Tempo & Rhythm ----
            onset_env = librosa.onset.onset_strength(y=y, sr=sr)
            tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
            features["tempo"] = float(tempo[0]) if len(tempo) > 0 else 0.0

            onsets = librosa.onset.onset_detect(y=y, sr=sr, onset_envelope=onset_env)
            if len(onsets) > 2:
                onset_intervals = np.diff(onsets)
                features["onset_regularity"] = float(
                    np.std(onset_intervals) / (np.mean(onset_intervals) + 1e-6)
                )
            else:
                features["onset_regularity"] = 0.5

            # ---- 8. Pause / Silence Analysis ----
            intervals = librosa.effects.split(y, top_db=30)
            if len(intervals) > 1:
                pause_durations = []
                for i in range(1, len(intervals)):
                    pause = (intervals[i][0] - intervals[i - 1][1]) / sr
                    pause_durations.append(pause)

                features["pause_mean"] = float(np.mean(pause_durations))
                features["pause_std"] = float(np.std(pause_durations))
                features["pause_regularity"] = float(
                    np.std(pause_durations) / (np.mean(pause_durations) + 1e-6)
                )
                features["num_pauses"] = len(pause_durations)
            else:
                features["pause_mean"] = 0.0
                features["pause_std"] = 0.0
                features["pause_regularity"] = 0.5
                features["num_pauses"] = 0

            # ---- 9. Energy contour smoothness ----
            if len(rms) > 3:
                rms_diff = np.diff(rms)
                rms_diff2 = np.diff(rms_diff)
                features["energy_smoothness"] = float(
                    np.std(rms_diff2) / (np.std(rms_diff) + 1e-8)
                )
            else:
                features["energy_smoothness"] = 1.0

            # ---- 10. Silence floor analysis ----
            silent_parts = []
            for i in range(len(intervals) - 1):
                gap_start = intervals[i][1]
                gap_end = intervals[i + 1][0]
                if gap_end > gap_start:
                    silent_segment = y[gap_start:gap_end]
                    if len(silent_segment) > 0:
                        silent_parts.append(np.std(silent_segment))

            if silent_parts:
                features["silence_floor_std"] = float(np.mean(silent_parts))
                features["silence_floor_uniformity"] = float(
                    np.std(silent_parts) / (np.mean(silent_parts) + 1e-8)
                )
            else:
                features["silence_floor_std"] = 0.01
                features["silence_floor_uniformity"] = 1.0

            # ---- 11. Breathing detection ----
            breathing_candidates = 0
            total_gaps = max(len(intervals) - 1, 1)

            for i in range(len(intervals) - 1):
                gap_start = intervals[i][1]
                gap_end = intervals[i + 1][0]
                gap_len = gap_end - gap_start
                gap_duration = gap_len / sr

                if 0.15 < gap_duration < 0.8 and gap_len > 0:
                    segment = y[gap_start:gap_end]
                    seg_energy = np.mean(segment ** 2)
                    seg_zcr = np.mean(np.abs(np.diff(np.signbit(segment).astype(int))))

                    if seg_energy > 1e-6 and seg_zcr > 0.1:
                        breathing_candidates += 1

            features["breathing_ratio"] = float(breathing_candidates / total_gaps)
            features["breathing_count"] = breathing_candidates

            # ---- 12. Sub-band energy distribution ----
            S_power = np.abs(librosa.stft(y)) ** 2
            n_freq = S_power.shape[0]
            band_size = n_freq // 4

            band_energies = []
            for b in range(4):
                start = b * band_size
                end = start + band_size
                band_energies.append(float(np.mean(S_power[start:end])))

            total_energy = sum(band_energies) + 1e-8
            band_ratios = [e / total_energy for e in band_energies]
            features["band_energy_uniformity"] = float(np.std(band_ratios))

            return features, None

        except Exception as e:
            logger.error(f"Feature extraction error: {e}")
            return None, str(e)

    def score_features(self, features):
        """
        Score features using trained ML model (v5) or basic fallback.

        v5: Trained ML classifier replaces 400+ lines of hand-tuned rules.
        """
        if not features:
            return 0.5, ["Feature extraction failed"]

        if ML_MODEL is not None:
            return self._score_with_ml_model(features)

        return self._score_basic_fallback(features)

    def _score_with_ml_model(self, features):
        """Use trained ML model for classification."""
        try:
            feature_vec = []
            for col in ML_FEATURE_COLUMNS:
                val = features.get(col, 0.0)
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    val = 0.0
                feature_vec.append(float(val))

            X = np.array([feature_vec])
            X = np.nan_to_num(X, nan=0.0, posinf=100.0, neginf=-100.0)

            proba = ML_MODEL.predict_proba(X)[0]
            ai_probability = float(proba[1])  # class 1 = AI_GENERATED

            evidence = self._build_ml_evidence(features, ai_probability)
            return ai_probability, evidence

        except Exception as e:
            logger.error(f"ML model scoring failed: {e}, falling back")
            return self._score_basic_fallback(features)

    def _build_ml_evidence(self, features, ai_prob):
        """Generate human-readable explanation of key features."""
        evidence = []

        is_lossy = features.get("is_lossy_format", 0) > 0.5
        fmt = "lossy (MP3/compressed)" if is_lossy else "lossless"

        mfcc_r = features.get("mfcc_temporal_consistency", 0.5)
        breathing = features.get("breathing_count", 0)
        hnr = features.get("hnr", 15)
        silence = features.get("silence_floor_std", 0.01)
        flux_cov = features.get("spectral_flux_cov", 1.0)
        num_pauses = features.get("num_pauses", 0)

        if ai_prob > 0.60:
            if mfcc_r > 0.80:
                evidence.append(f"Smooth temporal transitions (MFCC r={mfcc_r:.3f})")
            if breathing == 0 and num_pauses >= 2:
                evidence.append(f"No breathing across {num_pauses} pauses")
            if silence < 0.002:
                evidence.append(f"Clean digital silence (floor={silence:.5f})")
            if hnr > 20:
                evidence.append(f"Very clean signal (HNR={hnr:.1f}dB)")
            if flux_cov < 0.6:
                evidence.append(f"Uniform spectral dynamics (flux CoV={flux_cov:.3f})")
        elif ai_prob < 0.40:
            if hnr < 5:
                evidence.append(f"Background noise present (HNR={hnr:.1f}dB)")
            if flux_cov > 1.0:
                evidence.append(f"Variable spectral dynamics (flux CoV={flux_cov:.3f})")
            if breathing > 0:
                evidence.append(f"Breathing detected ({breathing} instances)")
            if mfcc_r < 0.60:
                evidence.append(f"Natural temporal variation (MFCC r={mfcc_r:.3f})")
        else:
            evidence.append(f"Borderline features — HNR={hnr:.1f}dB, MFCC_r={mfcc_r:.3f}, flux_CoV={flux_cov:.3f}")

        evidence.append(f"Format: {fmt}, duration={features.get('duration', 0):.1f}s")
        evidence.append(f"[ML model: {ML_MODEL_INFO.get('n_train', '?')} training samples]")

        return evidence

    def _score_basic_fallback(self, features):
        """
        Minimal fallback when no trained model is available.
        Intentionally conservative — pushes toward Gemini-primary mode.
        """
        evidence = []
        scores = []

        hnr = features.get("hnr", 15)
        breathing = features.get("breathing_count", 0)
        num_pauses = features.get("num_pauses", 0)
        flux_cov = features.get("spectral_flux_cov", 1.0)

        if hnr < 3:
            evidence.append(f"Low HNR={hnr:.1f}dB (strong human indicator)")
            scores.append((0.15, 3.0))
        elif hnr > 25:
            evidence.append(f"Very clean signal HNR={hnr:.1f}dB")
            scores.append((0.75, 2.0))
        else:
            scores.append((0.50, 1.0))

        if breathing > 0:
            evidence.append(f"Breathing detected ({breathing})")
            scores.append((0.20, 2.5))
        elif num_pauses >= 3 and breathing == 0:
            evidence.append(f"No breathing across {num_pauses} pauses")
            scores.append((0.70, 1.5))
        else:
            scores.append((0.50, 0.5))

        if flux_cov > 1.2:
            evidence.append(f"Variable dynamics (flux CoV={flux_cov:.3f})")
            scores.append((0.25, 2.0))
        elif flux_cov < 0.4:
            evidence.append(f"Uniform dynamics (flux CoV={flux_cov:.3f})")
            scores.append((0.80, 2.0))
        else:
            scores.append((0.50, 1.0))

        if scores:
            total_w = sum(w for _, w in scores)
            ai_score = sum(s * w for s, w in scores) / total_w
        else:
            ai_score = 0.5

        # Low confidence without trained model
        ai_score = 0.5 + (ai_score - 0.5) * 0.7

        evidence.append("[Fallback mode — deploy voice_model.pkl for better accuracy]")
        return float(np.clip(ai_score, 0.0, 1.0)), evidence


# ================================================================
#  GEMINI ANALYZER (with model fallback chain)
# ================================================================

class GeminiAnalyzer:
    MODEL_CHAIN = [
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-1.5-flash",
    ]

    def __init__(self):
        self.models = {
            name: genai.GenerativeModel(name) for name in self.MODEL_CHAIN
        }
        self.blocked_until = {name: 0 for name in self.MODEL_CHAIN}

    def _get_prompt(self, language):
        return f"""You are an expert audio forensics analyst specializing in detecting AI-generated synthetic speech vs natural human speech.

Analyze this {language} audio sample carefully for signs of AI generation.

Check these specific characteristics:

1. PITCH PATTERNS: Is pitch unnaturally consistent or naturally variable?
2. PROSODY: Are stress, intonation, rhythm natural for {language}?
3. BREATHING: Are there natural breath sounds between phrases? ABSENCE of breathing is a STRONG AI indicator.
4. MICRO-VARIATIONS: Natural micro-tremors and fluctuations?
5. EMOTION: Genuine or synthetic emotional expression?
6. ARTIFACTS: Digital artifacts or unnatural transitions?
7. FORMANTS: Natural vocal tract formant transitions?
8. BACKGROUND: Natural room tone/ambient noise or completely clean/absent?

IMPORTANT: Modern AI TTS is very convincing. Look carefully for:
- No breathing between phrases = STRONG AI sign
- Too-perfect pronunciation without stumbles
- Unnaturally consistent pacing and cadence
- Completely clean background with zero room ambiance
- Robotic prosodic contour despite natural-sounding individual words

Return ONLY valid JSON (no markdown):

{{
  "classification": "AI_GENERATED" or "HUMAN",
  "confidence": 0.0 to 1.0,
  "explanation": "Detailed reason with specific observations",
  "details": {{
    "pitch_natural": true/false,
    "breathing_present": true/false,
    "emotion_genuine": true/false,
    "artifacts_detected": true/false,
    "prosody_natural": true/false
  }}
}}"""

    def analyze(self, audio_path, language):
        prompt = self._get_prompt(language)

        with open(audio_path, "rb") as f:
            audio_data = f.read()

        ext = os.path.splitext(audio_path)[1].lower().lstrip(".")
        mime_map = {
            "mp3": "audio/mpeg", "wav": "audio/wav",
            "ogg": "audio/ogg", "m4a": "audio/mp4",
            "flac": "audio/flac", "aac": "audio/aac",
            "webm": "audio/webm",
        }
        mime_type = mime_map.get(ext, "audio/mpeg")

        now = time.time()
        for model_name in self.MODEL_CHAIN:
            if now < self.blocked_until.get(model_name, 0):
                continue

            try:
                model = self.models[model_name]
                response = model.generate_content(
                    [
                        prompt,
                        {"mime_type": mime_type, "data": audio_data},
                    ],
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.1,
                        max_output_tokens=500,
                    ),
                )

                text = response.text.strip()
                text = text.replace("```json", "").replace("```", "").strip()
                result = json.loads(text)

                if "classification" in result and "confidence" in result:
                    logger.info(
                        f"Gemini ({model_name}): {result['classification']} "
                        f"({result['confidence']:.2f})"
                    )
                    return result

            except Exception as e:
                err_str = str(e).lower()
                if "429" in err_str or "quota" in err_str or "rate" in err_str:
                    self.blocked_until[model_name] = now + 65
                    logger.warning(f"{model_name} rate-limited, trying next")
                    continue
                else:
                    logger.error(f"{model_name} error: {e}")
                    continue

        logger.error("All Gemini models exhausted")
        return None


# ================================================================
#  HYBRID VOICE DETECTOR
# ================================================================

class HybridVoiceDetector:
    """
    Combines Gemini + ML-scored Librosa features.

    v5 Weights:
      With trained model: Gemini 50% / ML-Librosa 50%
      Without model:      Gemini 75% / Basic-Librosa 25%
      Single engine:      100% of whichever is available
    """

    def __init__(self):
        self.gemini = GeminiAnalyzer()
        self.librosa_analyzer = AudioFeatureAnalyzer()

    def detect(self, audio_path, language):
        gemini_result = None
        librosa_features = None
        librosa_error = None

        with ThreadPoolExecutor(max_workers=2) as pool:
            gemini_future = pool.submit(
                self.gemini.analyze, audio_path, language
            )
            librosa_future = pool.submit(
                self.librosa_analyzer.extract_features, audio_path
            )

            librosa_features, librosa_error = librosa_future.result(timeout=30)

            try:
                gemini_result = gemini_future.result(timeout=120)
            except Exception as e:
                logger.warning(f"Gemini future failed: {e}")
                gemini_result = None

        # ---- Librosa / ML ----
        librosa_available = librosa_features is not None and librosa_error is None
        if librosa_available:
            librosa_ai_score, evidence_list = (
                self.librosa_analyzer.score_features(librosa_features)
            )
            acoustic_evidence = "; ".join(evidence_list[:4])
        else:
            librosa_ai_score = 0.5
            acoustic_evidence = "Acoustic analysis unavailable"

        # ---- Gemini ----
        gemini_available = gemini_result is not None
        if gemini_available:
            gemini_cls = gemini_result.get("classification", "HUMAN")
            gemini_conf = float(gemini_result.get("confidence", 0.5))
            gemini_conf = min(max(gemini_conf, 0.0), 1.0)
            gemini_explanation = gemini_result.get("explanation", "")

            if gemini_cls == "AI_GENERATED":
                gemini_ai_score = gemini_conf
            else:
                gemini_ai_score = 1.0 - gemini_conf
        else:
            gemini_ai_score = None
            gemini_explanation = ""

        # ---- Combine (v5: adaptive weights) ----
        has_ml_model = ML_MODEL is not None

        if gemini_available and librosa_available:
            if has_ml_model:
                gemini_w, librosa_w = 0.50, 0.50
            else:
                gemini_w, librosa_w = 0.75, 0.25

            combined = gemini_w * gemini_ai_score + librosa_w * librosa_ai_score
            mode = "hybrid-ml" if has_ml_model else "hybrid-basic"
        elif librosa_available:
            combined = librosa_ai_score
            mode = "acoustic-ml" if has_ml_model else "acoustic-basic"
        elif gemini_available:
            combined = gemini_ai_score
            mode = "perceptual-only"
        else:
            return "HUMAN", 0.5, "Analysis engines unavailable"

        # ---- Classify (threshold 0.50) ----
        if combined >= 0.50:
            classification = "AI_GENERATED"
            confidence = combined
        else:
            classification = "HUMAN"
            confidence = 1.0 - combined

        confidence = round(min(max(confidence, 0.0), 1.0), 2)

        explanation = self._build_explanation(
            classification, gemini_explanation, acoustic_evidence,
            librosa_features, gemini_ai_score, librosa_ai_score, mode
        )

        return classification, confidence, explanation

    def _build_explanation(
        self, classification, gemini_exp, acoustic_exp,
        features, gemini_score, librosa_score, mode="hybrid-ml"
    ):
        parts = []

        if classification == "AI_GENERATED":
            parts.append("Voice identified as AI-generated.")
        else:
            parts.append("Voice identified as human speech.")

        if gemini_exp:
            parts.append(f"Perceptual analysis: {gemini_exp}")

        if features:
            metrics = [
                f"pitch_std={features.get('pitch_std', 0):.1f}Hz",
                f"jitter={features.get('jitter', 0):.4f}",
                f"shimmer={features.get('shimmer', 0):.4f}",
                f"HNR={features.get('hnr', 0):.1f}dB",
                f"MFCC_temporal_r={features.get('mfcc_temporal_consistency', 0):.3f}",
                f"spectral_flux_CoV={features.get('spectral_flux_cov', 0):.3f}",
                f"breathing_detected={features.get('breathing_count', 0)}",
                f"duration={features.get('duration', 0):.1f}s",
                f"lossy={'yes' if features.get('is_lossy_format', 0) > 0.5 else 'no'}",
            ]
            parts.append(f"Acoustic metrics: {', '.join(metrics)}.")

        if acoustic_exp and acoustic_exp != "Acoustic analysis unavailable":
            parts.append(f"Key findings: {acoustic_exp}")

        parts.append(f"[Analysis mode: {mode}]")

        return " ".join(parts)


# ================================================================
#  SECURITY
# ================================================================

def require_api_key(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        key = request.headers.get("x-api-key")
        if not key or key != API_KEY:
            return jsonify({"status": "error", "message": "Invalid API key"}), 401
        return f(*args, **kwargs)
    return wrapper


# ================================================================
#  VALIDATION
# ================================================================

def validate(data):
    if not data:
        return "Invalid JSON"
    if "language" not in data:
        return "Missing language"
    if data["language"] not in SUPPORTED_LANGUAGES:
        return "Unsupported language"
    if "audioFormat" not in data:
        return "Missing audioFormat"
    fmt = data["audioFormat"].lower()
    if fmt not in ("mp3", "wav", "ogg", "m4a", "flac", "webm"):
        return "Unsupported audio format (use mp3, wav, ogg, m4a, flac, or webm)"
    if "audioBase64" not in data:
        return "Missing audioBase64"
    if not data["audioBase64"]:
        return "Empty audio"
    return None


# ================================================================
#  API ENDPOINTS
# ================================================================

detector = HybridVoiceDetector()


@app.route("/api/voice-detection", methods=["POST"])
@require_api_key
def detect_voice():
    data = request.get_json()

    error = validate(data)
    if error:
        return jsonify({"status": "error", "message": error}), 400

    try:
        audio_bytes = base64.b64decode(data["audioBase64"])
    except Exception:
        return jsonify({"status": "error", "message": "Invalid base64"}), 400

    if len(audio_bytes) < 1024:
        return jsonify({"status": "error", "message": "Audio too small"}), 400

    audio_format = data.get("audioFormat", "mp3").lower()
    suffix = f".{audio_format}"

    path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(audio_bytes)
            path = f.name

        classification, confidence, explanation = detector.detect(
            path, data["language"]
        )

        return jsonify({
            "status": "success",
            "language": data["language"],
            "classification": classification,
            "confidenceScore": confidence,
            "explanation": explanation
        })

    except Exception as e:
        logger.error(f"Detection error: {e}")
        return jsonify({"status": "error", "message": "Internal error"}), 500

    finally:
        if path and os.path.exists(path):
            os.remove(path)


@app.route("/health")
def health():
    ml_status = "loaded" if ML_MODEL is not None else "not-found"
    return jsonify({
        "status": "healthy",
        "service": "voice-detection-api",
        "version": "5.0-ml-hybrid",
        "engines": ["gemini-model-chain", "ml-librosa"],
        "ml_model": ml_status,
        "ml_info": ML_MODEL_INFO or "No model — using Gemini-primary mode",
    })


# ================================================================
#  RUN
# ================================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
