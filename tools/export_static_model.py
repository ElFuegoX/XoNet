"""Export XoNet sentiment pipelines (joblib) to static files for in-browser inference.

The browser engine (xonet-engine.js) reproduces exactly what sklearn does at
prediction time for these pipelines:

  TfidfVectorizer(s) -> [FeatureUnion] -> CalibratedClassifierCV(LinearSVC, sigmoid)
  -> WeightedDecisionPipeline decision weights

Files written per model, in <out>/<key>/:
  meta.json          parameters, calibrators, decision weights, metrics
  vocab_<name>.txt   vocabulary terms, one per line, line number = feature index
  idf_<name>.f32     idf_ values (float32, little endian)
  coef.f32           LinearSVC coefficients, feature-major:
                     coef[j*F*C + f*C + c] for feature j, fold f, class c

Run from the XoNet repository root (so that `src.training.sentiment_pipeline`
can be unpickled):
    python export_static_model.py --model models/sentiment_pipeline_v3_tuned.joblib \
        --key v3_tuned --label "SVM Hybride v3 (Char+Word)" --out site/models \
        --x-test X_test.npy --y-test y_test.npy
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion

sys.path.insert(0, str(Path.cwd()))

DEFAULT_TOKEN_PATTERN = r"(?u)\b\w\w+\b"


def check_vectorizer(vec: TfidfVectorizer) -> None:
    assert isinstance(vec, TfidfVectorizer), type(vec)
    assert vec.analyzer in ("char_wb", "word"), vec.analyzer
    assert vec.lowercase is False
    assert vec.strip_accents is None and vec.preprocessor is None and vec.tokenizer is None
    assert vec.stop_words is None
    assert vec.binary is False and vec.use_idf is True and vec.sublinear_tf is True
    assert vec.norm == "l2"
    assert vec.dtype in (np.float64, "float64")
    if vec.analyzer == "word":
        assert vec.token_pattern == DEFAULT_TOKEN_PATTERN, vec.token_pattern


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--x-test", required=True)
    p.add_argument("--y-test", required=True)
    args = p.parse_args()

    wrapped = joblib.load(args.model)
    pipe = wrapped.pipeline
    tfidf = pipe.named_steps["tfidf"]
    model = pipe.named_steps["model"]

    if isinstance(tfidf, FeatureUnion):
        assert tfidf.transformer_weights is None
        named_vecs = list(tfidf.transformer_list)
    else:
        named_vecs = [("char", tfidf)]

    out = Path(args.out) / args.key
    out.mkdir(parents=True, exist_ok=True)

    vectorizers = []
    offset = 0
    for name, vec in named_vecs:
        check_vectorizer(vec)
        n = len(vec.vocabulary_)
        terms = [None] * n
        for term, idx in vec.vocabulary_.items():
            assert "\n" not in term
            terms[idx] = term
        assert all(t is not None for t in terms)
        (out / f"vocab_{name}.txt").write_text("\n".join(terms), encoding="utf-8")
        np.asarray(vec.idf_, dtype="<f4").tofile(out / f"idf_{name}.f32")
        vectorizers.append({
            "name": name,
            "analyzer": vec.analyzer,
            "ngram_range": list(vec.ngram_range),
            "n_features": n,
            "offset": offset,
            "vocab": f"vocab_{name}.txt",
            "idf": f"idf_{name}.f32",
        })
        offset += n
    n_features = offset

    classes = [int(c) for c in model.classes_]
    assert classes == [0, 1, 2], classes
    folds = []
    coefs = []
    for cc in model.calibrated_classifiers_:
        assert cc.method == "sigmoid", cc.method
        est = cc.estimator
        assert type(est).__name__ == "LinearSVC"
        assert [int(c) for c in est.classes_] == classes
        assert [int(c) for c in cc.classes] == classes
        assert est.coef_.shape == (3, n_features), est.coef_.shape
        assert len(cc.calibrators) == 3
        folds.append({
            "intercept": [float(v) for v in est.intercept_],
            "a": [float(c.a_) for c in cc.calibrators],
            "b": [float(c.b_) for c in cc.calibrators],
        })
        coefs.append(np.asarray(est.coef_, dtype=float))
    # (folds, classes, features) -> (features, folds, classes)
    coef = np.stack(coefs).transpose(2, 0, 1).astype("<f4")
    coef.tofile(out / "coef.f32")

    weights = wrapped.decision_weights
    X_test = np.load(args.x_test, allow_pickle=True)
    y_test = np.load(args.y_test)
    pred = wrapped.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1_macro": float(f1_score(y_test, pred, average="macro")),
        "n_test": int(len(y_test)),
    }

    meta = {
        "key": args.key,
        "label": args.label,
        "classes": classes,
        "class_names": {"0": "Neutre", "1": "Négatif", "2": "Positif"},
        "decision_weights": None if weights is None else [float(w) for w in weights],
        "n_features": n_features,
        "n_folds": len(folds),
        "vectorizers": vectorizers,
        "folds": folds,
        "coef": "coef.f32",
        "metrics": metrics,
        "metadata": {k: v for k, v in (wrapped.metadata or {}).items() if isinstance(v, (str, int, float, list))},
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    size = sum(f.stat().st_size for f in out.iterdir())
    print(f"{args.key}: {n_features} features, {len(folds)} folds, {size / 1e6:.1f} MB, "
          f"test accuracy={metrics['accuracy']:.4f} f1_macro={metrics['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
