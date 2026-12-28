"""Compare the speed of two YOLOv8 models on the same webcam or video frames."""
import argparse, csv, time

import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="0", help="0 = webcam, or a video path")
ap.add_argument("--frames", type=int, default=200)
args = ap.parse_args()

cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
frames = []
print("Collecting frames...")
while len(frames) < args.frames:
    ok, frame = cap.read()
    if not ok:
        break
    frames.append(frame)
cap.release()
if not frames:
    raise SystemExit("No frames read from the source.")

rows = []
for name in ("yolov8n.pt", "yolov8s.pt"):
    model = YOLO(name)
    model(frames[0], verbose=False)  # warm-up, not timed
    start = time.perf_counter()
    objects = sum(len(model(f, conf=0.4, verbose=False)[0].boxes) for f in frames)
    seconds = time.perf_counter() - start
    rows.append([name[:-3], len(frames), round(len(frames) / seconds, 1), round(objects / len(frames), 2)])
    print(rows[-1])

with open("benchmark.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "frames", "fps", "objects_per_frame"])
    w.writerows(rows)
