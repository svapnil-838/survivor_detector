"""Live test on a webcam index, video file or stream URL. Press q to quit.
Class 0 is 'person' in the stock model and 'survivor' in yours."""
import argparse
import time
import cv2
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--source", default="0", help="0, 1, ... or file path or URL")
p.add_argument("--weights", default="yolo26n.pt")
p.add_argument("--imgsz", type=int, default=416)
p.add_argument("--conf", type=float, default=0.4)
args = p.parse_args()

model = YOLO(args.weights)
cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
if not cap.isOpened():
    raise SystemExit(f"cannot open source {args.source}")
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = time.perf_counter()
    result = model.predict(frame, imgsz=args.imgsz, conf=args.conf, classes=[0], verbose=False)[0]
    ms = (time.perf_counter() - t) * 1000
    view = result.plot()
    cv2.putText(view, f"{ms:.0f} ms  n={len(result.boxes)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    if view.shape[1] > 1280:
        view = cv2.resize(view, (1280, int(view.shape[0] * 1280 / view.shape[1])))
    cv2.imshow("detect", view)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
