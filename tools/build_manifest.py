"""Write models/index.json (list shown in the model picker) from each model's meta.json."""
import json
import sys
from pathlib import Path

ORDER = ["v3_tuned", "v2"]
DEFAULT = "v3_tuned"


def main(models_dir: str) -> None:
    root = Path(models_dir)
    models = []
    for key in ORDER:
        meta_path = root / key / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        size = sum(f.stat().st_size for f in (root / key).iterdir())
        models.append({
            "key": key,
            "label": meta["label"],
            "accuracy": f"{meta['metrics']['accuracy'] * 100:.1f}%",
            "f1_macro": f"{meta['metrics']['f1_macro'] * 100:.1f}%",
            "path": f"models/{key}/",
            "size_mb": round(size / 1e6, 1),
        })
    manifest = {"default_model": DEFAULT, "models": models}
    (root / "index.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "models")
