"""Build dataset/ from a Label Studio 'YOLO with images' export plus background frames.
The split comes from the train__/val__/test__ tag in each file name, so one video never lands in two splits."""
import argparse
import shutil
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("export", help="folder of the unzipped export (contains images/ and labels/)")
args = p.parse_args()

export, root = Path(args.export), Path("dataset")
if not (export / "images").is_dir():
    raise SystemExit(f"no images/ folder inside {export}")
if root.exists():
    shutil.rmtree(root)
count = {s: [0, 0] for s in ("train", "val", "test")}  # [images, background]

def add(img, label_text):
    split = next((s for s in count if f"{s}__" in img.name), None)
    if split is None:
        print("skipped (no split tag):", img.name)
        return
    for kind in ("images", "labels"):
        (root / kind / split).mkdir(parents=True, exist_ok=True)
    shutil.copy(img, root / "images" / split / img.name)
    (root / "labels" / split / f"{img.stem}.txt").write_text(label_text)
    count[split][0] += 1
    count[split][1] += not label_text.strip()

for img in sorted((export / "images").iterdir()):
    label = export / "labels" / f"{img.stem}.txt"
    add(img, label.read_text() if label.exists() else "")
for img in sorted(Path("data", "frames_bg").glob("*.jpg")):
    add(img, "")

(root / "data.yaml").write_text(
    f"path: '{root.resolve().as_posix()}'\ntrain: images/train\nval: images/val\n"
    "test: images/test\nnames:\n  0: survivor\n")
for split, (n, bg) in count.items():
    print(f"{split}: {n} images, {bg} without a person")
