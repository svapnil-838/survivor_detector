from pathlib import Path
import cv2
import torch
import csv
import time
import numpy as np
from ultralytics import YOLO

# ---------------- CONFIGURATION ----------------

ROOT = Path(__file__).resolve().parent

FRAME_DIR = ROOT / "data" / "frames"
OUTPUT_DIR = ROOT / "auto_annotated" / "tiled_all_frames"
PREVIEW_DIR = OUTPUT_DIR / "previews"

MODEL_NAME = "yolo26s.pt"

TILE_W = 384
TILE_H = 216
OVERLAP = 0.25

IMAGE_SIZE = 640
CONFIDENCE = 0.25
NMS_THRESHOLD = 0.45

DEVICE = 0 if torch.cuda.is_available() else "cpu"

# ------------------------------------------------


def get_positions(length, tile_size, overlap):
    """Generate tile starting positions while covering the full image."""

    if length <= tile_size:
        return [0]

    stride = int(tile_size * (1 - overlap))

    positions = list(range(0, length - tile_size + 1, stride))

    last_position = length - tile_size

    if positions[-1] != last_position:
        positions.append(last_position)

    return positions


def calculate_iou(box1, box2):
    """Calculate intersection over union between two boxes."""

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    if union == 0:
        return 0

    return intersection / union


def apply_nms(boxes, scores, threshold):
    """Remove duplicate detections."""

    if len(boxes) == 0:
        return []

    order = np.argsort(scores)[::-1]
    keep = []

    while len(order) > 0:
        current = order[0]
        keep.append(current)

        remaining = []

        for index in order[1:]:
            iou = calculate_iou(boxes[current], boxes[index])

            if iou < threshold:
                remaining.append(index)

        order = np.array(remaining, dtype=int)

    return keep


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    images = sorted(
        list(FRAME_DIR.glob("*.jpg")) +
        list(FRAME_DIR.glob("*.jpeg")) +
        list(FRAME_DIR.glob("*.png"))
    )

    if not images:
        print("ERROR: No images found in data/frames.")
        return

    print("---------------------------------------")
    print("       TILED DETECTION TEST")
    print("---------------------------------------")

    print(f"Model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")
    print(f"Total frames: {len(images)}")
    print(f"Confidence: {CONFIDENCE}")
    print("---------------------------------------")

    model = YOLO(MODEL_NAME)

    results_csv = OUTPUT_DIR / "results.csv"

    total_detections = 0
    total_before_nms = 0
    total_time = 0

    with open(results_csv, "w", newline="") as csvfile:

        writer = csv.writer(csvfile)

        writer.writerow([
            "Frame",
            "Detections Before NMS",
            "Detections After NMS",
            "Processing Time (seconds)"
        ])

        for frame_number, image_path in enumerate(images, start=1):

            start_time = time.time()

            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Skipping unreadable image: {image_path.name}")
                continue

            height, width = image.shape[:2]

            x_positions = get_positions(width, TILE_W, OVERLAP)
            y_positions = get_positions(height, TILE_H, OVERLAP)

            all_boxes = []
            all_scores = []

            tile_count = 0

            for y in y_positions:
                for x in x_positions:

                    x2 = min(x + TILE_W, width)
                    y2 = min(y + TILE_H, height)

                    tile = image[y:y2, x:x2]

                    if tile.size == 0:
                        continue

                    tile_count += 1

                    predictions = model.predict(
                        source=tile,
                        imgsz=IMAGE_SIZE,
                        conf=CONFIDENCE,
                        classes=[0],
                        device=DEVICE,
                        verbose=False
                    )

                    for result in predictions:

                        if result.boxes is None:
                            continue

                        for detection in result.boxes:

                            box = detection.xyxy[0].cpu().numpy()

                            # Convert tile coordinates
                            # into original image coordinates.

                            x1 = box[0] + x
                            y1 = box[1] + y
                            x2_box = box[2] + x
                            y2_box = box[3] + y

                            all_boxes.append([
                                x1, y1, x2_box, y2_box
                            ])

                            all_scores.append(
                                float(detection.conf[0])
                            )

            before_nms = len(all_boxes)

            keep = apply_nms(
                all_boxes,
                all_scores,
                NMS_THRESHOLD
            )

            final_boxes = [all_boxes[i] for i in keep]
            final_scores = [all_scores[i] for i in keep]

            # Draw detections on original image.

            preview = image.copy()

            for box, score in zip(final_boxes, final_scores):

                x1, y1, x2_box, y2_box = map(int, box)

                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2_box = max(0, min(x2_box, width - 1))
                y2_box = max(0, min(y2_box, height - 1))

                cv2.rectangle(
                    preview,
                    (x1, y1),
                    (x2_box, y2_box),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    preview,
                    f"Person {score:.2f}",
                    (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 255, 0),
                    1
                )

            # Save preview.

            output_path = PREVIEW_DIR / f"{image_path.stem}_tiled.jpg"

            cv2.imwrite(str(output_path), preview)

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            processing_time = time.time() - start_time

            total_detections += len(final_boxes)
            total_before_nms += before_nms
            total_time += processing_time

            writer.writerow([
                image_path.name,
                before_nms,
                len(final_boxes),
                round(processing_time, 3)
            ])

            print(
                f"[{frame_number}/{len(images)}] "
                f"{image_path.name} | "
                f"Tiles: {tile_count} | "
                f"Before NMS: {before_nms} | "
                f"After NMS: {len(final_boxes)} | "
                f"Time: {processing_time:.2f}s"
            )

    average_time = total_time / len(images)

    print("\n---------------------------------------")
    print("             TEST COMPLETE")
    print("---------------------------------------")

    print(f"Frames processed: {len(images)}")
    print(f"Total detections before NMS: {total_before_nms}")
    print(f"Total detections after NMS: {total_detections}")
    print(f"Average time per frame: {average_time:.2f}s")
    print(f"Processing throughput: {len(images) / total_time:.2f} FPS")

    print(f"\nPreviews: {PREVIEW_DIR}")
    print(f"CSV results: {results_csv}")


if __name__ == "__main__":
    main()