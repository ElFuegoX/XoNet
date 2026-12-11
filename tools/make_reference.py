"""Write scikit-learn reference outputs used by parity_test.js.

Run from the XoNet repository root after train_release_models.py:
    python make_reference.py --models build/models --out build/parity
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path.cwd()))

EDGE_CASES = [
    "A ɖò ganji", "Nùɖúɖú élɔ víví ɖeji", "Xwe nabi a ɖo?", "sɔ̀ nù énɛ́ yì xwé", "a nɔ bló nŭ gidigidì",
    "mɛ atɔn gble wu", "  multiple   spaces\t\ttabs\nnewline ", "😀 emoji test 😡 ɖɔ", "123 456 7a", "a", "xx",
    "Ɛ Ɔ Ɖ MAJUSCULES", "word_with_underscore et_tout", "café naïve", " nbsp test ", "em space",
    "zero​width joiner", "x\u0085y nel", "a\u001cb sep", "Ằ combining ̀́ marks", "!!! ??? ...",
    "Mi kú ɖé, nɔ ɖo gbɛ̀ ǎ.", "un ɖó xomɛ ɖagbe tawun", "é nyɔ̌ ǎ", "Mawu ni kɔn nyɔna dó mi jí",
    "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 math letters", "ﬁ ligature", "ǅ titlecase", "x" * 300, " ".join(["gbɛ"] * 50),
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True, help="folder with the .joblib files and X_test.npy")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    models = Path(args.models)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X_test = np.load(models / "X_test.npy", allow_pickle=True)
    texts = [str(t) for t in X_test] + EDGE_CASES
    ref = {"texts": texts, "n_test": len(X_test), "models": {}}
    for key, fn in [("v3_tuned", "sentiment_pipeline_v3_tuned.joblib"), ("v2", "sentiment_pipeline_v2.joblib")]:
        model = joblib.load(models / fn)
        probs = np.asarray(model.predict_proba(texts), dtype=float)
        labels = [int(model.classes_[i]) for i in np.argmax(probs, axis=1)]
        ref["models"][key] = {"probs": probs.tolist(), "labels": labels}
        if key == "v3_tuned":
            char_vec, word_vec = [v for _, v in model.pipeline.named_steps["tfidf"].transformer_list]
            sample = texts[:500] + EDGE_CASES
            char_an, word_an = char_vec.build_analyzer(), word_vec.build_analyzer()
            analyzers = {"texts": sample, "char": [char_an(t) for t in sample],
                         "word": [word_an(t) for t in sample], "strip": [t.strip() for t in sample]}
    (out / "python_reference.json").write_text(json.dumps(ref, ensure_ascii=False), encoding="utf-8")
    (out / "analyzers.json").write_text(json.dumps(analyzers, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(texts)} reference predictions to {out}")


if __name__ == "__main__":
    main()
