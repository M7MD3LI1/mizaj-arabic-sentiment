"""Train and evaluate both candidate models, save the winner.

Usage:  python train.py [--seed 42] [--test-size 0.2]
Writes: metrics.json, confusion_matrix.csv, top_features.md (repo root)
        artifacts/model.joblib, artifacts/metadata.json (gitignored)
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

from .data import REPO_ROOT, load_dataset
from .model import ARTIFACTS_DIR, build_model, save_model, with_probabilities

MODEL_KINDS = ["logistic_regression", "linear_svc", "complement_nb"]


def evaluate(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        "per_class": {
            label: {
                "precision": round(float(report[label]["precision"]), 4),
                "recall": round(float(report[label]["recall"]), 4),
                "f1": round(float(report[label]["f1-score"]), 4),
                "support": int(report[label]["support"]),
            }
            for label in ("negative", "positive")
        },
        "confusion_matrix": confusion_matrix(
            y_test, y_pred, labels=["negative", "positive"]
        ).tolist(),
    }


def top_terms(pipeline, n: int = 25) -> dict:
    """Strongest word-level features per class from the linear coefficients."""
    features = pipeline.named_steps["features"]
    word_vectorizer = dict(features.transformer_list)["word"]
    word_names = list(word_vectorizer.get_feature_names_out())
    classifier = pipeline.named_steps["classifier"]
    if hasattr(classifier, "coef_"):
        coef = classifier.coef_[0]
    else:  # ComplementNB: difference of per-class log probabilities
        coef = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
    # FeatureUnion concatenates [word | char]; word block comes first.
    word_coef = coef[: len(word_names)]
    # classes_ is alphabetical: [negative, positive], so a positive
    # coefficient pushes toward "positive".
    order = word_coef.argsort()
    return {
        "positive": [
            {"term": word_names[i], "weight": round(float(word_coef[i]), 4)}
            for i in order[::-1][:n]
        ],
        "negative": [
            {"term": word_names[i], "weight": round(float(word_coef[i]), 4)}
            for i in order[:n]
        ],
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args(argv)

    df, dataset_stats = load_dataset()
    print(f"clean dataset: {len(df)} rows, {dataset_stats['label_counts']}")
    # Test is held out first; model selection uses a validation split carved
    # from the remaining data, so the test set never influences the choice.
    X_pool, X_test, y_pool, y_test = train_test_split(
        df["text"], df["label"],
        test_size=args.test_size, random_state=args.seed, stratify=df["label"],
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.15,
        random_state=args.seed, stratify=y_pool,
    )
    print(f"train={len(X_train)}  validation={len(X_val)}  test={len(X_test)} "
          f"(stratified, seed={args.seed})")

    results, validation = {}, {}
    for kind in MODEL_KINDS:
        model = build_model(kind)
        model.fit(X_train, y_train)
        validation[kind] = evaluate(model, X_val, y_val)
        results[kind] = evaluate(model, X_test, y_test)
        print(f"{kind}: validation macro_f1={validation[kind]['macro_f1']} "
              f"test accuracy={results[kind]['accuracy']} "
              f"test macro_f1={results[kind]['macro_f1']}")

    best_kind = max(MODEL_KINDS, key=lambda k: validation[k]["macro_f1"])
    print(f"selected: {best_kind} (highest validation macro F1)")

    # Refit the winner on train+validation (the full non-test pool) in a
    # form that yields probabilities for the CLI/API.
    final_pipeline = build_model(best_kind)
    final_pipeline.fit(X_pool, y_pool)
    final_model = with_probabilities(build_model(best_kind), X_pool, y_pool) \
        if best_kind == "linear_svc" else final_pipeline
    model_path = save_model(final_model)
    print(f"saved model -> {model_path}")

    metrics = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "test_size": args.test_size,
        "split": {"train_rows": int(len(X_train)),
                  "validation_rows": int(len(X_val)),
                  "test_rows": int(len(X_test)),
                  "final_model_trained_on": int(len(X_pool))},
        "dataset": dataset_stats,
        "validation": validation,
        "models": results,
        "selected_model": best_kind,
        "selection": "highest validation macro F1; reported test metrics are "
                     "for models trained on the train split only, while the "
                     "saved model is refit on train+validation",
        "features": "TF-IDF word 1-2 grams (max 60000) + char_wb 3-5 grams "
                    "(max 60000), sublinear_tf, Arabic normalization preprocessor",
    }
    (REPO_ROOT / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    cm = results[best_kind]["confusion_matrix"]
    with open(REPO_ROOT / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["actual\\predicted", "negative", "positive"])
        writer.writerow(["negative", cm[0][0], cm[0][1]])
        writer.writerow(["positive", cm[1][0], cm[1][1]])

    terms = top_terms(final_pipeline)
    lines = [
        "# Strongest word features",
        "",
        f"Per-feature weights of the selected model (`{best_kind}`), word-level",
        "TF-IDF features only. Positive weight pushes toward the positive class.",
        "",
        "| Positive terms | Weight | Negative terms | Weight |",
        "|---|---:|---|---:|",
    ]
    for pos, neg in zip(terms["positive"], terms["negative"]):
        lines.append(f"| {pos['term']} | {pos['weight']} | {neg['term']} | {neg['weight']} |")
    (REPO_ROOT / "top_features.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "metadata.json").write_text(
        json.dumps(
            {"selected_model": best_kind,
        "selection": "highest validation macro F1; reported test metrics are "
                     "for models trained on the train split only, while the "
                     "saved model is refit on train+validation", "seed": args.seed,
             "test_macro_f1": results[best_kind]["macro_f1"],
             "labels": ["negative", "positive"]},
            ensure_ascii=False, indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    return metrics


if __name__ == "__main__":
    main()
