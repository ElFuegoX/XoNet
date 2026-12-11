"""Reproduce XoNet's final sentiment models (v3 tuned + v2) for deployment.

Mirrors the final-fit step of src/training/tune_sentiment_v3.py and
src/training/train_sentiment_v2.py: same data, same stratified split
(random_state=42), same hyperparameters and the decision weights recorded in
models/metrics_v3_tuned.json and models/metrics_v2.json. Only the final model of
each script is refitted (train+val), then evaluated on the held-out test set.

Usage (from the repository root):
    python /path/to/train_release_models.py --out /tmp/models
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path.cwd()))
from src.training.sentiment_pipeline import WeightedDecisionPipeline  # noqa: E402

LABEL_NAMES = {0: "Neutre", 1: "Negatif", 2: "Positif"}


def load_splits(path: str):
    df = pd.read_csv(path, sep="|")
    df["sentiment_final"] = pd.to_numeric(df["sentiment_final"], errors="coerce")
    df = df.dropna(subset=["fon", "sentiment_final"]).copy()
    df["label"] = df["sentiment_final"].astype(int)
    df = df[df["label"].isin(LABEL_NAMES)]
    X = np.asarray(df["fon"].astype(str).to_numpy(), dtype=object)
    y = np.asarray(df["label"].to_numpy(), dtype=int)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def v3_pipeline(C: float, max_features: int = 150_000) -> Pipeline:
    union = FeatureUnion([
        ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 6), max_features=max_features,
            min_df=2, sublinear_tf=True, lowercase=False, norm="l2"
        )),
        ("word", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 5), max_features=max_features // 2,
            min_df=2, sublinear_tf=True, lowercase=False, norm="l2"
        )),
    ])
    return Pipeline([
        ("tfidf", union),
        ("model", CalibratedClassifierCV(
            estimator=LinearSVC(C=C, max_iter=5000, random_state=42), cv=3,
        )),
    ])


def v2_pipeline() -> Pipeline:
    vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 6), max_features=80_000,
        sublinear_tf=True, min_df=2, lowercase=False, norm="l2",
    )
    return Pipeline([
        ("tfidf", vec),
        ("model", CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, max_iter=5000, random_state=42), cv=3,
        )),
    ])


def strip_stop_words(pipeline: Pipeline) -> None:
    """Drop TfidfVectorizer.stop_words_ (introspection only, huge when pickled)."""
    tfidf = pipeline.named_steps["tfidf"]
    vectorizers = [v for _, v in tfidf.transformer_list] if isinstance(tfidf, FeatureUnion) else [tfidf]
    for vec in vectorizers:
        if hasattr(vec, "stop_words_"):
            vec.stop_words_ = None


def evaluate(model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1_macro": float(f1_score(y_test, pred, average="macro")),
        "f1_weighted": float(f1_score(y_test, pred, average="weighted")),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/corpus_final.csv")
    parser.add_argument("--out", required=True)
    parser.add_argument("--only", choices=["v3", "v2"], default=None)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test = load_splits(args.data)
    X_tv = np.concatenate([X_train, X_val])
    y_tv = np.concatenate([y_train, y_val])
    print(f"train={len(X_train)} val={len(X_val)} test={len(X_test)}", flush=True)
    np.save(out / "X_test.npy", X_test, allow_pickle=True)
    np.save(out / "y_test.npy", y_test)

    summary = {}
    m3 = json.loads(Path("models/metrics_v3_tuned.json").read_text(encoding="utf-8"))
    m2 = json.loads(Path("models/metrics_v2.json").read_text(encoding="utf-8"))

    if args.only in (None, "v3"):
        best = max(m3["validation_results"], key=lambda r: r["validation"]["f1_macro_tuned"])
        t0 = perf_counter()
        pipe = v3_pipeline(C=best["C"], max_features=m3["max_features"])
        pipe.fit(X_tv, y_tv)
        wrapped = WeightedDecisionPipeline(
            pipeline=pipe,
            decision_weights=np.asarray(best["weights"], dtype=float),
            label_names=LABEL_NAMES,
            metadata={"model_name": f"hybrid_char_word_svm_c{best['C']}", "selection_metric": "f1_macro"},
        )
        strip_stop_words(pipe)
        res = evaluate(wrapped, X_test, y_test)
        res["seconds"] = perf_counter() - t0
        res["expected"] = m3["test"]
        summary["v3_tuned"] = res
        joblib.dump(wrapped, out / "sentiment_pipeline_v3_tuned.joblib", compress=3)
        print("v3", json.dumps(res), flush=True)

    if args.only in (None, "v2"):
        best_name = m2["best_model"]
        weights = m2["validation_results"][best_name]["decision_weights"]
        t0 = perf_counter()
        pipe = v2_pipeline()
        pipe.fit(X_tv, y_tv)
        wrapped = WeightedDecisionPipeline(
            pipeline=pipe,
            decision_weights=np.asarray(weights, dtype=float) if weights is not None else None,
            label_names=LABEL_NAMES,
            metadata={"model_name": best_name, "selection_metric": "f1_macro", "decision_weights": weights},
        )
        strip_stop_words(pipe)
        res = evaluate(wrapped, X_test, y_test)
        res["seconds"] = perf_counter() - t0
        res["expected"] = {k: m2["test"][k] for k in ("accuracy", "f1_macro", "f1_weighted")}
        summary["v2"] = res
        joblib.dump(wrapped, out / "sentiment_pipeline_v2.joblib", compress=3)
        print("v2", json.dumps(res), flush=True)

    (out / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
