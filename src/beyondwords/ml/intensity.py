"""Regression heads for the HaessigDB mean listener intensity scale."""
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

TASK = "perceived_frustration_intensity"
FILENAME = "intensity.joblib"


def matrices(bundle, transcripts, features):
    inputs = {}
    if transcripts is not None:
        inputs["text"] = bundle["text_vectorizer"].transform(transcripts)
    if features is not None:
        inputs["audio"] = bundle["audio_scaler"].transform(features) / np.sqrt(features.shape[1])
    if "text" in inputs and "audio" in inputs:
        inputs["combined"] = hstack([inputs["text"], csr_matrix(inputs["audio"])], format="csr")
    return inputs


def fit(transcripts, features, ratings, metadata=None):
    bundle = {
        "schema_version": 1,
        "text_vectorizer": TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                           token_pattern=r"(?u)\b\w+\b").fit(transcripts),
        "audio_scaler": StandardScaler().fit(features),
        "metadata": dict(metadata or {}, task=TASK),
    }
    bundle["models"] = {
        name: Ridge(alpha=1.0, solver="lsqr").fit(matrix, ratings)
        for name, matrix in matrices(bundle, transcripts, features).items()
    }
    return bundle


def predict(bundle, transcripts, features):
    return {
        name: np.clip(bundle["models"][name].predict(matrix), 1, 10)
        for name, matrix in matrices(bundle, transcripts, features).items()
        if name in bundle["models"]
    }
