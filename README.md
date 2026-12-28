# Real-Time Object Detection for Robotic Systems

## Problem
A robot needs to know what is in front of it and roughly where, quickly enough to react.

## Method
- YOLOv8n, pretrained on the COCO dataset (80 classes). The model was not trained in this project.
- OpenCV reads a webcam, video or image and shows the detections.
- Each object is marked left, center or right and saved to `detections.csv`.

## How to run
```bash
pip install -r requirements.txt
python detect.py                      # webcam, press q to quit
python detect.py --source video.mp4 --save out.mp4
```

## Results
| Hardware | Model | Frames | Average inference FPS |
|---|---|---|---|
| Laptop (Intel Core i5-1235U) | yolov8n | 4046 | 14.6 |

## Demo
![Detection demo](demo.png)

![Second demo](demo2.png)

## Limitations
- Detects only COCO classes.
- Can give false detections in poor lighting (for example, a face was once labelled "cat").
- Left/center/right is image position, not real distance.

## Credits
Uses [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0). Code written with AI assistance.
