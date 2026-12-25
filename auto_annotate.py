from pathlib import Path
import shutil
import cv2
import torch
from ultralytics import YOLO

# Project directories
ROOT = Path(__file__).resolve().parent

FRAME_DIRS = [
    ROOT / "data" / "frames",
    ROOT / "data" / "frames_bg"
]

DATASET_DIR = ROOT / "dataset"
PREVIEW_DIR = ROOT / "auto_annotated" / "previews"

# Detection settings
MODEL_NAME = "yolo26n.pt"
IMAGE_SIZE = 960
CONFIDENCE = 0.15

# Use NVIDIA GPU if available
DEVICE = 0 if torch.cuda.is_available() else "cpu"

print("-----------------------------------")
print("       AUTOMATIC ANNOTATION")
print("-----------------------------------")
print("Device:", "RTX GPU" if DEVICE == 0 else "CPU")
print("Image size:", IMAGE_SIZE)
print("Confidence:", CONFIDENCE)

# Load pretrained YOLO model
model = YOLO(MODEL_NAME)

# Create dataset folders
splits = ["train", "val", "test"]

for split in splits:
    (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

# Find all extracted frames
image_extensions = {".jpg", ".jpeg", ".png"}

image_files = []

for folder in FRAME_DIRS:
    if folder.exists():
        image_files.extend(
            file for file in folder.iterdir()
            if file.suffix.lower() in image_extensions
        )

if not image_files:
    print("ERROR: No frames found.")
    print("Run extract_frames.py first.")
    raise SystemExit

print("Total frames:", len(image_files))

# Statistics
total_detections = 0
processed = 0

for index, image_path in enumerate(sorted(image_files), start=1):

    filename = image_path.name

    # Identify original dataset split from filename
    if filename.startswith("val__"):
        split = "val"
    elif filename.startswith("test__"):
        split = "test"
    else:
        split = "train"

    # Destination paths
    image_output = DATASET_DIR / "images" / split / filename
    label_output = DATASET_DIR / "labels" / split / (image_path.stem + ".txt")

    # Copy original image
    shutil.copy2(image_path, image_output)

    # Read image dimensions
    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", filename)
        continue

    height, width = image.shape[:2]

    # Run person detection
    results = model.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        classes=[0],       # COCO class 0 = person
        device=DEVICE,
        verbose=False
    )

    result = results[0]

    yolo_labels = []
    detection_count = 0

    if result.boxes is not None:

        for box in result.boxes.xyxy.cpu().numpy():

            x1, y1, x2, y2 = box

            # Convert bounding boxes to YOLO format
            x_center = ((x1 + x2) / 2) / width
            y_center = ((y1 + y2) / 2) / height

            box_width = (x2 - x1) / width
            box_height = (y2 - y1) / height

            # Class 0 = survivor
            label = (
                f"0 {x_center:.6f} {y_center:.6f} "
                f"{box_width:.6f} {box_height:.6f}"
            )

            yolo_labels.append(label)
            detection_count += 1

    # Save labels.
    # Empty file means no person was detected in this image.
    with open(label_output, "w") as file:
        file.write("\n".join(yolo_labels))

    # Save visual preview
    preview = result.plot()
    cv2.imwrite(str(PREVIEW_DIR / filename), preview)

    total_detections += detection_count
    processed += 1

    print(
        f"[{processed}/{len(image_files)}] "
        f"{filename} | {detection_count} people detected"
    )

# Create YOLO dataset configuration
yaml_content = f"""path: {DATASET_DIR.as_posix()}
train: images/train
val: images/val
test: images/test

names:
  0: survivor
"""

(DATASET_DIR / "data.yaml").write_text(yaml_content)

print("\n-----------------------------------")
print("ANNOTATION COMPLETED")
print("-----------------------------------")
print("Frames processed:", processed)
print("Total detections:", total_detections)
print("Dataset location:", DATASET_DIR)
print("Preview location:", PREVIEW_DIR)
print("Dataset config:", DATASET_DIR / "data.yaml")