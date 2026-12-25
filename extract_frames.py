"""Save frames from videos/{train,val,test}/ for labelling.
Videos with '_bg' in the name (no person anywhere) go to data/frames_bg and need no labelling."""
import argparse
from pathlib import Path
import cv2

p = argparse.ArgumentParser()
p.add_argument("--fps", type=float, default=2.0, help="frames saved per second of video")
args = p.parse_args()

total = 0
for split in ("train", "val", "test"):
    for video in sorted(Path("videos", split).glob("*")):
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            print(f"skipped (cannot open): {video}")
            continue
        step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) / args.fps))
        out = Path("data", "frames_bg" if "_bg" in video.stem else "frames")
        out.mkdir(parents=True, exist_ok=True)
        i = saved = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                name = f"{split}__{video.stem}__{i:06d}.jpg"
                cv2.imencode(".jpg", frame)[1].tofile(str(out / name))
                saved += 1
            i += 1
        cap.release()
        total += saved
        print(f"{video}: {saved} frames -> {out}")
print("total:", total)
