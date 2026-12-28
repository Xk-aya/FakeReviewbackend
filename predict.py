"""
Fake Review Prediction Module — Multi-Signal Ensemble
Fuses: TF-IDF + Linguistic features + Character n-grams + Meta-classifier
The meta-classifier scores SVC + LR decision functions plus linguistic cues,
and the fake/genuine label uses the threshold tuned during training.
"""
import joblib
import numpy as np
from pathlib import Path
import re
from sklearn.pipeline import Pipeline

from features import TextFeatureExtractor

MODEL_PATH = Path(__file__).parent / "model" / "ensemble_model.pkl"
_pkg = joblib.load(MODEL_PATH)

_feature_union = _pkg["feature_union"]
_clf_svc = _pkg["clf_svc"]
_clf_lr = _pkg["clf_lr"]
_meta_clf = _pkg["meta_classifier"]
_baseline = _pkg["baseline"]
_cat_mean = _pkg["category_means"]
_threshold = float(_pkg.get("threshold", 0.5))
_ling_extractor = TextFeatureExtractor()

# CJK character ranges (Chinese / Japanese / Korean). The model is trained on
# English reviews only; CJK input has no TF-IDF coverage and gets misclassified
# with false confidence, so we detect it and answer honestly instead.
_CJK_RE = re.compile(r'[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]')

LANGUAGE_NOTICE = (
    "This demo model is trained on English reviews only "
    "(Amazon + Yelp datasets). Please paste an English review."
)


def _meta_input_dim() -> int:
    """Meta-classifier input width (2 for legacy models, 13 for upgraded)."""
    est = _meta_clf.named_steps["clf"] if isinstance(_meta_clf, Pipeline) else _meta_clf
    return int(est.n_features_in_)


def _meta_features(X_combined, texts):
    """Meta-classifier input: SVC + LR decision scores, plus the 11
    linguistic features for upgraded models."""
    svc_dec = _clf_svc.decision_function(X_combined)
    lr_dec = _clf_lr.decision_function(X_combined)
    if _meta_input_dim() > 2:
        ling = _ling_extractor.transform(texts)
        return np.column_stack([svc_dec, lr_dec, ling])
    return np.column_stack([svc_dec, lr_dec])


def _extract_meta_features(text):
    """Extract same linguistic features for reason tags."""
    words = text.split()
    chars = len(text)
    n_words = len(words) if words else 1
    n_sents = text.count('.') + text.count('!') + text.count('?') + 1
    return {
        "length": chars,
        "word_count": n_words,
        "avg_word_len": chars / n_words if n_words else 0,
        "exclamation_ratio": text.count('!') / n_sents,
        "caps_ratio": sum(1 for c in text if c.isupper()) / max(chars, 1),
        "hype_words": len(re.findall(r'\b(amazing|best|great|love|awesome|excellent|perfect|wonderful|fantastic|must buy|changed my life)\b', text.lower())),
        "template_phrase": 1 if any(w in text.lower() for w in ['i would recommend', 'highly recommend', 'must buy']) else 0,
    }


def predict_single(text: str, rating: float = None, category: str = None, use_ensemble: bool = True) -> dict:
    """Predict single review. Returns label, confidence, signal breakdown."""
    # Build features
    X_combined = _feature_union.transform([text])

    if _CJK_RE.search(text):
        return {
            "label": "unknown",
            "confidence": None,
            "proba_fake": None,
            "use_ensemble": use_ensemble,
            "language_notice": LANGUAGE_NOTICE,
            "signals": {"svc_signal": None, "lr_signal": None},
        }

    if use_ensemble:
        svc_dec = _clf_svc.decision_function(X_combined)[0]
        lr_dec = _clf_lr.decision_function(X_combined)[0]
        meta_X = _meta_features(X_combined, [text])
        proba = _meta_clf.predict_proba(meta_X)[0]
        proba_fake = float(proba[1])
        pred = 1 if proba_fake >= _threshold else 0
    else:
        pred = _baseline.predict([text])[0]
        dec = _baseline.decision_function([text])[0]
        proba_fake = 1 / (1 + np.exp(-dec * 0.5))

    label = "fake" if pred == 1 else "genuine"
    confidence = proba_fake if pred == 1 else (1 - proba_fake)

    # Signal contributions (approximate from meta weights)
    signals = {
        "svc_signal": round(float(1 / (1 + np.exp(-svc_dec * 0.5))), 4) if use_ensemble else None,
        "lr_signal": round(float(1 / (1 + np.exp(-lr_dec * 0.5))), 4) if use_ensemble else None,
    }

    return {
        "label": label,
        "confidence": round(float(confidence), 4),
        "proba_fake": round(float(proba_fake), 4),
        "use_ensemble": use_ensemble,
        "signals": signals,
    }


def predict_batch(texts: list[str], use_ensemble: bool = True) -> list[dict]:
    """Batch prediction."""
    X_combined = _feature_union.transform(texts)

    if use_ensemble:
        meta_X = _meta_features(X_combined, texts)
        probas = _meta_clf.predict_proba(meta_X)
        preds = (probas[:, 1] >= _threshold).astype(int)
    else:
        preds = _baseline.predict(texts)
        decs = _baseline.decision_function(texts)
        probas = None

    results = []
    for i, pred in enumerate(preds):
        if use_ensemble:
            proba_fake = float(probas[i][1])
        else:
            proba_fake = 1 / (1 + np.exp(-decs[i] * 0.5))
        label = "fake" if pred == 1 else "genuine"
        confidence = proba_fake if pred == 1 else (1 - proba_fake)
        results.append({
            "label": label,
            "confidence": round(float(confidence), 4),
            "proba_fake": round(float(proba_fake), 4),
        })

    # Override CJK items: the model cannot judge non-English text honestly.
    for i, text in enumerate(texts):
        if _CJK_RE.search(text):
            results[i] = {"label": "unknown", "confidence": None,
                          "language_notice": LANGUAGE_NOTICE}
    return results


def get_evaluation() -> dict:
    """Return cached evaluation results."""
    return _pkg.get("evaluation", [])


def get_reason_tags(text: str) -> list[str]:
    """Generate human-readable reason tags for a review."""
    if _CJK_RE.search(text):
        return []
    reasons = []
    t = text.lower()
    f = _extract_meta_features(text)

    if f["exclamation_ratio"] > 0.3 or "!!!" in text:
        reasons.append("Excessive exclamation marks")
    if f["hype_words"] >= 3:
        reasons.append("Promotional hype words")
    if f["template_phrase"]:
        reasons.append("Template/recommend phrase")
    if f["word_count"] < 10:
        reasons.append("Very short review")
    if f["avg_word_len"] < 3.5 and f["word_count"] > 5:
        reasons.append("Simple vocabulary pattern")
    if f["caps_ratio"] > 0.15:
        reasons.append("Excessive capitalization")
    if any(w in t for w in ["changed my life", "best purchase ever", "must buy"]):
        reasons.append("Exaggerated sentiment")
    if len(set(text.lower().split())) / max(len(text.split()), 1) < 0.6:
        reasons.append("Repetitive wording")

    return reasons

# backend reload trigger (pkl updated by train_models.py)

# reload trigger 2: evaluation list updated (multi-domain entries)

# reload trigger 3: upgraded model (13-dim meta + threshold)
