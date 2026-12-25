"""Fine-tune YOLO26n on the survivor dataset."""
import argparse
from ultralytics import YOLO

if __name__ == "__main__":  # required on Windows
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()
    YOLO("yolo26n.pt").train(
        data="dataset/data.yaml", epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, patience=25, degrees=10, hsv_v=0.6,
        project="runs_survivor", name="train")
