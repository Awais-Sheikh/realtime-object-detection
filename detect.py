"""Real-time object detection for robotic perception (pretrained YOLOv8 + OpenCV)."""
import argparse
import csv
import time

import cv2
from ultralytics import YOLO


def position(box, width):
    """Tell a robot whether the object is on the left, centre or right."""
    centre = (box[0] + box[2]) / 2
    if centre < width / 3:
        return "left"
    if centre > 2 * width / 3:
        return "right"
    return "center"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="0 = webcam, or image/video path")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--save", help="output video file, e.g. out.mp4")
    ap.add_argument("--log", default="detections.csv")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    model = YOLO(args.model)
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")

    writer, frames, total = None, 0, 0.0
    with open(args.log, "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["frame", "object", "confidence", "position"])
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            start = time.perf_counter()
            result = model(frame, conf=args.conf, verbose=False)[0]
            elapsed = time.perf_counter() - start
            frames += 1
            total += elapsed

            image = result.plot()
            for box in result.boxes:
                name = model.names[int(box.cls)]
                pos = position(box.xyxy[0].tolist(), frame.shape[1])
                log.writerow([frames, name, f"{float(box.conf):.2f}", pos])
            cv2.putText(image, f"FPS: {1 / elapsed:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if args.save:
                if writer is None:
                    h, w = image.shape[:2]
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                             cap.get(cv2.CAP_PROP_FPS) or 20, (w, h))
                writer.write(image)
            if not args.no_show:
                cv2.imshow("Detection (press q to quit)", image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    if frames:
        print(f"Frames: {frames} | Average inference FPS: {frames / total:.1f}")


if __name__ == "__main__":
    main()
