"""
Train all classifiers and evaluate — Fake Review Detection System

Modes:
  1. Within-dataset hold-out evaluation (Amazon, 80/20 split)
  2. Cross-dataset testing (Amazon <-> Yelp, normalized text) — requires
     datasets/yelp_spam.csv
  3. Multi-domain training: combined 80% of both domains, per-domain hold-out test
  4. Refit on combined data (Amazon + Yelp) and save model package
     (model/ensemble_model.pkl)

Usage:
    cd backend
    python train_models.py

Note: GradientBoosting is slow (hours on this dataset size) and needs ~2-3 GB
of free RAM while training — close IntelliJ IDEA / browsers before running.
"""
import csv
import os
import re
import shutil
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from features import TextFeatureExtractor

BACKEND_DIR = Path(__file__).parent
AMAZON_CSV = BACKEND_DIR / "fake reviews dataset.csv"
YELP_CSV = BACKEND_DIR / "datasets" / "yelp_spam.csv"
MODEL_PATH = BACKEND_DIR / "model" / "ensemble_model.pkl"

RANDOM_STATE = 42

# ============================================================================
# CLASSIFIERS
# ============================================================================
CLASSIFIERS = {
    "TF-IDF + LinearSVC (Baseline)": Pipeline([
        ('tfidf', TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words='english')),
        ('clf', LinearSVC()),
    ]),
    "TF-IDF + LogisticRegression": Pipeline([
        ('tfidf', TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words='english')),
        ('clf', LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ]),
    "TF-IDF + GradientBoosting": Pipeline([
        ('tfidf', TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words='english')),
        ('clf', GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE)),
    ]),
    "TF-IDF + MultinomialNB": Pipeline([
        ('tfidf', TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words='english')),
        ('clf', MultinomialNB()),
    ]),
    "TF-IDF + RandomForest": Pipeline([
        ('tfidf', TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words='english')),
        ('clf', RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)),
    ]),
}


# ============================================================================
# DATA LOADING
# ============================================================================
def load_amazon_csv(path=AMAZON_CSV):
    """Amazon fake reviews dataset. CG = computer-generated (fake=1), OR = original (genuine=0)."""
    texts, labels = [], []
    with open(path, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            t = (row.get('text_') or '').strip()
            lab = (row.get('label') or '').strip().upper()
            if not t or lab not in ('CG', 'OR'):
                continue
            texts.append(t)
            labels.append(1 if lab == 'CG' else 0)
    return texts, np.array(labels)


def load_generic_csv(path, text_col='text', label_col='label'):
    """Generic two-column CSV loader (e.g. Yelp: text,label with 1=fake, 0=genuine)."""
    texts, labels = [], []
    with open(path, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            t = (row.get(text_col) or '').strip()
            if not t:
                continue
            labels.append(int(row[label_col]))
            texts.append(t)
    return texts, np.array(labels)


def normalize_texts(texts):
    """Lowercase + strip punctuation — matches the Yelp dataset's preprocessed format.

    The Yelp CSV ships with lowercase, punctuation-free text while Amazon is raw.
    Cross-dataset testing normalizes BOTH sides so it measures domain shift,
    not format mismatch. The production model still trains on raw text.
    """
    return [re.sub(r'[^\w\s]', ' ', t.lower()) for t in texts]


# ============================================================================
# MULTI-SIGNAL ENSEMBLE (the system's own model)
# Fuses: word TF-IDF + char n-grams + linguistic features via meta-classifier
# ============================================================================
class MultiSignalEnsemble:
    """Multi-signal ensemble.

    Meta-classifier inputs (13 dims):
      - SVC and LR raw decision scores on the fused feature union
      - 11 linguistic features (hype words, exclamation ratio, caps, etc.)
    The linguistic signals let the meta learner catch promotional patterns
    that TF-IDF alone under-weights on short reviews.
    """

    def __init__(self):
        self.feature_union = FeatureUnion([
            ('word_tfidf', TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words='english')),
            ('char_tfidf', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=5000)),
            ('linguistic', TextFeatureExtractor()),
        ])
        self.clf_svc = LinearSVC()
        self.clf_lr = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        self.meta_classifier = Pipeline([
            ('scale', StandardScaler()),
            ('clf', LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ])
        self._ling = TextFeatureExtractor()

    def _meta_features(self, texts, X=None):
        if X is None:
            X = self.feature_union.transform(texts)
        ling = self._ling.fit_transform(texts) if not hasattr(self._ling, '_fitted') else self._ling.transform(texts)
        self._ling._fitted = True
        return np.column_stack([
            self.clf_svc.decision_function(X),
            self.clf_lr.decision_function(X),
            ling,
        ])

    def fit(self, texts, y):
        X = self.feature_union.fit_transform(texts)
        self.clf_svc.fit(X, y)
        self.clf_lr.fit(X, y)
        self.meta_classifier.fit(self._meta_features(texts, X), y)
        return self

    def predict(self, texts):
        return self.meta_classifier.predict(self._meta_features(texts))

    def predict_proba(self, texts):
        return self.meta_classifier.predict_proba(self._meta_features(texts))


# ============================================================================
# MULTI-DOMAIN TRAINING EVALUATION
# Train on the combined 80% of both domains, test on each domain's hold-out 20%.
# This is the setting the production model uses (raw text, both datasets).
# ============================================================================
def multi_domain_evaluation(amazon, yelp):
    amz_tr, amz_te, amz_ytr, amz_yte = train_test_split(
        amazon[0], amazon[1], test_size=0.2, random_state=RANDOM_STATE, stratify=amazon[1])
    yp_tr, yp_te, yp_ytr, yp_yte = train_test_split(
        yelp[0], yelp[1], test_size=0.2, random_state=RANDOM_STATE, stratify=yelp[1])

    train_texts = list(amz_tr) + list(yp_tr)
    train_labels = np.concatenate([amz_ytr, yp_ytr])
    print(f"\n  Train: combined Amazon {len(amz_ytr)} + Yelp {len(yp_ytr)} = {len(train_labels)}")
    print("  Test:  each domain's held-out 20% (raw text, production setting)")

    results = []
    for model_name, clf in CLASSIFIERS.items():
        print(f"    [{model_name}] training...", flush=True)
        clf.fit(train_texts, train_labels)
        for name, texts, y in (("Amazon", amz_te, amz_yte), ("Yelp", yp_te, yp_yte)):
            y_pred = clf.predict(texts)
            entry = evaluate_predictions(f"{model_name} (Combined→{name})", y, y_pred)
            results.append(entry)
            print(f"    {model_name} → {name}: F1={entry['f1']}", flush=True)
    print("    [Multi-Signal Ensemble] training...", flush=True)
    ens = MultiSignalEnsemble().fit(train_texts, train_labels)
    for name, texts, y in (("Amazon", amz_te, amz_yte), ("Yelp", yp_te, yp_yte)):
        y_pred = ens.predict(texts)
        entry = evaluate_predictions(
            f"Multi-Signal Ensemble (Combined→{name})", y, y_pred, ens.predict_proba(texts))
        results.append(entry)
        print(f"    Multi-Signal Ensemble → {name}: F1={entry['f1']}", flush=True)
    return results


# ============================================================================
# EVALUATION HELPERS
# ============================================================================
def evaluate_predictions(name, y_true, y_pred, y_proba=None):
    entry = {
        'model': name,
        'accuracy': round(float(accuracy_score(y_true, y_pred)), 4),
        'precision': round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        'recall': round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        'f1': round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        'confusion': confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_proba is not None:
        try:
            entry['auc'] = round(float(roc_auc_score(y_true, y_proba[:, 1])), 4)
        except Exception:
            pass
    return entry


def cross_dataset_evaluation(dataA, nameA, dataB, nameB, normalized=False):
    """Train every classifier on dataset A, test on dataset B."""
    texts_tr, y_tr = dataA
    texts_te, y_te = dataB
    suffix = " (normalized)" if normalized else ""
    results = []
    print(f"\n  Train: {nameA} ({len(y_tr)} samples) → Test: {nameB} ({len(y_te)} samples)")
    for model_name, clf in CLASSIFIERS.items():
        print(f"    [{model_name}] training...", flush=True)
        clf.fit(texts_tr, y_tr)
        y_pred = clf.predict(texts_te)
        entry = evaluate_predictions(f"{model_name} ({nameA}→{nameB}){suffix}", y_te, y_pred)
        results.append(entry)
        print(f"    {model_name}: F1={entry['f1']}", flush=True)
    print("    [Multi-Signal Ensemble] training...", flush=True)
    ens = MultiSignalEnsemble().fit(texts_tr, y_tr)
    y_pred = ens.predict(texts_te)
    entry = evaluate_predictions(
        f"Multi-Signal Ensemble ({nameA}→{nameB}){suffix}", y_te, y_pred, ens.predict_proba(texts_te))
    results.append(entry)
    print(f"    Multi-Signal Ensemble: F1={entry['f1']}", flush=True)
    return results


# ============================================================================
# MAIN
# ============================================================================
def main():
    all_results = []

    # ------------------------------------------------------------------
    # Load datasets
    # ------------------------------------------------------------------
    amazon = load_amazon_csv()
    print(f"[Load] Amazon: {len(amazon[1])} reviews "
          f"({int(amazon[1].sum())} fake / {int((1 - amazon[1]).sum())} genuine)")

    yelp = None
    yelp_path = Path(__file__).parent / "datasets" / "yelp_spam.csv"
    if yelp_path.exists():
        yelp = load_generic_csv(str(yelp_path), text_col="text", label_col="label")
        print(f"[Load] Yelp: {len(yelp[1])} reviews "
              f"({int(yelp[1].sum())} fake / {int((1 - yelp[1]).sum())} genuine)")
    else:
        print(f"[Load] Yelp dataset not found at {yelp_path} — only Amazon will be used.")

    # ------------------------------------------------------------------
    # Mode 1: Within-dataset hold-out evaluation (Amazon)
    # ------------------------------------------------------------------
    print("=" * 60)
    print("MODE 1: Within-Dataset Hold-Out Evaluation (Amazon)")
    print("=" * 60)
    X_train, X_test, y_train, y_test = train_test_split(
        amazon[0], amazon[1], test_size=0.2, random_state=RANDOM_STATE, stratify=amazon[1])
    print(f"[Split] Train: {len(y_train)} | Test: {len(y_test)}")

    for model_name, clf in CLASSIFIERS.items():
        print(f"  [{model_name}] training...", flush=True)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        entry = evaluate_predictions(model_name, y_test, y_pred)
        all_results.append(entry)
        print(f"  {model_name}: F1={entry['f1']} Acc={entry['accuracy']}", flush=True)

    # Tune the fake/genuine decision threshold on a validation slice of the
    # training data (no test leakage), then fit the final ensemble on all of
    # X_train and evaluate with the tuned threshold.
    print("  [Multi-Signal Ensemble] tuning decision threshold...", flush=True)
    sub_tr, val_t, sub_ytr, val_y = train_test_split(
        X_train, y_train, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train)
    tmp_ens = MultiSignalEnsemble().fit(sub_tr, sub_ytr)
    val_proba = tmp_ens.predict_proba(val_t)[:, 1]
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.95, 0.01):
        f1 = f1_score(val_y, (val_proba >= t).astype(int))
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    threshold = round(best_t, 2)
    print(f"  [Tune] Decision threshold = {threshold} (validation F1 = {best_f1:.4f})", flush=True)

    print("  [Multi-Signal Ensemble] training...", flush=True)
    ensemble = MultiSignalEnsemble().fit(X_train, y_train)
    y_proba = ensemble.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    entry = evaluate_predictions("Multi-Signal Ensemble", y_test, y_pred, y_proba)
    all_results.append(entry)
    print(f"  Multi-Signal Ensemble: F1={entry['f1']} Acc={entry['accuracy']} (threshold={threshold})", flush=True)

    # ------------------------------------------------------------------
    # Mode 2: Cross-Dataset
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("MODE 2: Cross-Dataset Testing (Amazon ↔ Yelp)")
    print("=" * 60)
    if yelp is not None:
        print("\n  [Note] Cross-dataset uses NORMALIZED text (lowercase, no punctuation) on "
              "both datasets, to isolate domain shift from format mismatch.")
        amazon_norm = (normalize_texts(amazon[0]), amazon[1])
        yelp_norm = (normalize_texts(yelp[0]), yelp[1])
        cd_results = cross_dataset_evaluation(amazon_norm, "Amazon", yelp_norm, "Yelp", normalized=True)
        all_results.extend(cd_results)
        cd_results = cross_dataset_evaluation(yelp_norm, "Yelp", amazon_norm, "Amazon", normalized=True)
        all_results.extend(cd_results)

        # --------------------------------------------------------------
        # Mode 3: Multi-Domain Training
        # --------------------------------------------------------------
        print("\n" + "=" * 60)
        print("MODE 3: Multi-Domain Training (Combined 80% → Per-Domain Hold-Out)")
        print("=" * 60)
        md_results = multi_domain_evaluation(amazon, yelp)
        all_results.extend(md_results)
    else:
        print(f"\n[Skip] Yelp dataset not found at {yelp_path}. Skipping cross-dataset testing.")

    # ------------------------------------------------------------------
    # Mode 4: Refit on combined data (Amazon + Yelp) and save package
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("MODE 4: Refit on Combined Data & Save Model Package")
    print("=" * 60)
    if yelp is not None:
        all_texts = amazon[0] + yelp[0]
        all_labels = np.concatenate([amazon[1], yelp[1]])
        print(f"[Fit] Training data: Amazon {len(amazon[1])} + Yelp {len(yelp[1])} "
              f"= {len(all_labels)} reviews")
    else:
        all_texts, all_labels = amazon
        print(f"[Fit] Training data: Amazon only ({len(all_labels)} reviews)")

    final_ensemble = MultiSignalEnsemble().fit(all_texts, all_labels)
    print("[Fit] Ensemble trained")
    final_baseline = CLASSIFIERS["TF-IDF + LinearSVC (Baseline)"].fit(all_texts, all_labels)
    print("[Fit] Baseline trained")

    package = {
        'feature_union': final_ensemble.feature_union,
        'clf_svc': final_ensemble.clf_svc,
        'clf_lr': final_ensemble.clf_lr,
        'meta_classifier': final_ensemble.meta_classifier,
        'baseline': final_baseline,
        'category_means': {},
        'threshold': threshold,
        'evaluation': all_results,
    }

    MODEL_PATH.parent.mkdir(exist_ok=True)
    backup_path = MODEL_PATH.with_name("ensemble_model.backup.pkl")
    if MODEL_PATH.exists():
        shutil.copy2(MODEL_PATH, backup_path)
        print(f"[Save] Existing model backed up to {backup_path.name}")

    tmp_path = MODEL_PATH.with_name("ensemble_model.tmp.pkl")
    joblib.dump(package, tmp_path)
    joblib.load(tmp_path)  # verify the package loads before replacing
    os.replace(tmp_path, MODEL_PATH)
    print(f"[Save] Model package saved to {MODEL_PATH}")
    print(f"[Save] {len(all_results)} evaluation entries included")

    print("\n[Done] Training complete. Restart the backend to load the new model.")


if __name__ == "__main__":
    main()
