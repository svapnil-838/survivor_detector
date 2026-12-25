"""Accuracy on the unseen test videos."""
import argparse
from pathlib import Path
from ultralytics import YOLO

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--conf", type=float, default=0.4, help="threshold you will fly with")
    args = p.parse_args()

    model = YOLO(args.weights)
    m = model.val(data="dataset/data.yaml", split="test", imgsz=args.imgsz, plots=True)
    print(f"\nprecision {m.box.mp:.3f}  recall {m.box.mr:.3f}  "
          f"mAP50 {m.box.map50:.3f}  mAP50-95 {m.box.map:.3f}")

    empty = [f for f in Path("dataset/images/test").iterdir()
             if not Path("dataset/labels/test", f.stem + ".txt").read_text().strip()]
    if empty:
        false = sum(len(model.predict(str(f), imgsz=args.imgsz, conf=args.conf,
                                      verbose=False)[0].boxes) > 0 for f in empty)
        print(f"false alarms on empty frames at conf {args.conf}: {false}/{len(empty)}")
    else:
        print("no empty test frames; add a _bg video to videos/test")
