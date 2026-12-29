"""Model definition: TF-IDF (word + character n-grams) with linear models."""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .normalize import normalize_text

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"

LABELS = ["negative", "positive"]


def build_features() -> FeatureUnion:
    """Word n-grams capture vocabulary; char_wb n-grams capture dialect
    spelling variation and morphology (prefixes/suffixes) that word
    features miss on short, noisy tweets."""
    word = TfidfVectorizer(
        preprocessor=normalize_text,
        ngram_range=(1, 2),
        min_df=2,
        max_features=60_000,
        sublinear_tf=True,
    )
    char = TfidfVectorizer(
        preprocessor=normalize_text,
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=60_000,
        sublinear_tf=True,
    )
    return FeatureUnion([("word", word), ("char", char)])


def build_model(kind: str = "logistic_regression") -> Pipeline:
    if kind == "logistic_regression":
        # C values chosen on a validation split carved from the training
        # data (see README); stronger regularization generalizes better on
        # this noisy, weakly-labelled corpus.
        classifier = LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced", solver="lbfgs"
        )
    elif kind == "linear_svc":
        classifier = LinearSVC(C=0.1, class_weight="balanced", max_iter=3000)
    elif kind == "complement_nb":
        classifier = ComplementNB()
    else:
        raise ValueError(f"unknown model kind: {kind!r}")
    return Pipeline([("features", build_features()), ("classifier", classifier)])


def with_probabilities(pipeline: Pipeline, X, y) -> Pipeline:
    """Return a fitted pipeline that can produce probabilities.

    Logistic regression already can. LinearSVC cannot, so it is wrapped in
    sigmoid (Platt) calibration fitted with 3-fold cross-validation on the
    training data.
    """
    if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
        pipeline.fit(X, y)
        return pipeline
    calibrated = CalibratedClassifierCV(pipeline, method="sigmoid", cv=3)
    calibrated.fit(X, y)
    return calibrated


def predict_text(model, text: str) -> dict:
    """Predict sentiment for one text; returns label + per-class probability."""
    probabilities = model.predict_proba([text])[0]
    classes = [str(c) for c in model.classes_]
    best = int(probabilities.argmax())
    return {
        "text": text,
        "label": classes[best],
        "probability": round(float(probabilities[best]), 4),
        "probabilities": {
            label: round(float(p), 4) for label, p in zip(classes, probabilities)
        },
    }


def save_model(model, path: Path = MODEL_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path: Path = MODEL_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"trained model not found at {path}; run `python train.py` first"
        )
    return joblib.load(path)
