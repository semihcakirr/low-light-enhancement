"""Prepare all 500 validated LOL-v1 image pairs for the static browser demo."""
from pathlib import Path
import json
import shutil
from enhance import paired_images


def main():
    root = Path(__file__).resolve().parent
    output = root / "web_demo" / "data"
    pairs = []
    for split, count in (("eval15", 15), ("our485", 485)):
        matched = paired_images(root / "data", split)
        if len(matched) != count:
            raise ValueError(f"Expected {count} LOL-v1 pairs in {split}; found {len(matched)}")
        for stem, low, high in matched:
            pairs.append({"id": f"{split}/{stem}", "split": split,
                          "name": stem, "low": f"data/{split}/low/{low.name}",
                          "high": f"data/{split}/high/{high.name}"})
            for kind, path in (("low", low), ("high", high)):
                dest = output / split / kind / path.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
    (output / "pairs.js").write_text("window.LOL_PAIRS = " + json.dumps(pairs) + ";\n", encoding="utf-8")
    print(f"Browser demo ready: {len(pairs)} pairs. Run python -m http.server 8080 --bind 127.0.0.1 --directory web_demo")


if __name__ == "__main__":
    main()
