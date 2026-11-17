"""Feature extractors for fake review detection."""
import numpy as np
import re
from sklearn.base import BaseEstimator, TransformerMixin


class TextFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extracts linguistic deception cues and structural patterns."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        features = []
        for text in X:
            words = text.split()
            chars = len(text)
            n_words = len(words) if words else 1
            n_sents = text.count('.') + text.count('!') + text.count('?') + 1

            features.append([
                chars,
                n_words,
                chars / n_words if n_words else 0,
                text.count('!') / n_sents,
                text.count('?') / n_sents,
                sum(1 for c in text if c.isupper()) / max(chars, 1),
                len(re.findall(r'\b(amazing|best|great|love|awesome|excellent|perfect|wonderful|fantastic|must buy|changed my life)\b', text.lower())),
                len(re.findall(r'\b(terrible|worst|awful|horrible|bad|disappoint|waste|broken|defective)\b', text.lower())),
                text.count('.') / n_sents,
                1 if '!!!' in text else 0,
                1 if any(w in text.lower() for w in ['i would recommend', 'highly recommend', 'must buy']) else 0,
            ])
        return np.array(features)
