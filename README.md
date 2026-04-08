# Fall Pose Detector

A separate fall detection MVP built with Ultralytics models.

This version now uses a split pipeline:

- `YOLO detect` finds all people in the frame
- an in-project `ByteTrack`-style tracker keeps person IDs stable
- `YOLO pose` only runs on suspicious tracks that show a rapid drop or posture collapse
- fall scoring combines bbox event signals and selective pose geometry

This is useful for prototyping, but it is still a heuristic `fall suspect` detector, not a production-grade medical or safety system.

## Features

- Real-time person detection from webcam or video file
- Stable person boxes for more people in wide CCTV scenes
- ByteTrack-inspired two-stage IoU tracking for more stable person IDs
- Selective pose refinement only for suspicious tracks
- Temporal transition logic for `standing -> dropping -> low posture`
- Combined bbox-event and pose-event fall scoring
- Live side panel with strongest score, pose metrics, and alert history
- Cooldown + streak gating to reduce noisy one-frame alerts
- Jetson CSI camera support

## Requirements

- Python 3.8+
- `ultralytics`
- `numpy`
- `opencv-python` on desktop environments

Default model locations:

```text
models/yolo26n.pt
models/yolo26n-pose.pt
```

If the file is missing, Ultralytics can download it automatically on first run.

Tracking note:

- This project now uses an in-project `ByteTrack`-style tracker design for multi-person CCTV scenes.
- It does not vendor the official ByteTrack codebase or add a new runtime dependency.
- New tracks need `--tracker-min-confirmed-hits` matches before they can trigger a fall alert. Until then they are shown as `track?`.

## Installation

From this folder:

```bash
cd /Users/nyangbari/Programming/yolo-fall-pose-detector
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

## Run

Use the default webcam:

```bash
python3 app.py
```

Use a video file:

```bash
python3 app.py --source /absolute/path/to/video.mp4
```

When you use `--source` with a video file, the composed detector UI is also saved automatically to:

```text
outputs/<video-name>_ui.mp4
```

Use a Jetson CSI camera:

```bash
python3 app.py --camera-mode csi --camera-sensor-id 0
```

Adjust sensitivity:

```bash
python3 app.py --detect-confidence 0.15 --confidence 0.35 --streak 10 --event-score-threshold 0.55
```

To exit, focus the detector window and press `q`.

## What Counts As A Fall Suspect

By default the app raises a suspect state when a visible person either:

- shows a suspicious bbox event such as a rapid downward shift, a wider box, or a collapsed height
- and then selective pose refinement confirms a low / fallen posture
- or remains in a suspicious latched pose state for several frames

Useful intuition:

- higher `--wide-box-threshold`: stricter about the person looking horizontal
- lower `--torso-angle-threshold`: stricter about torso flatness
- lower `--compact-pose-threshold`: stricter about compressed vertical posture
- lower `--detect-confidence`: tracks smaller or weaker person detections more aggressively
- lower `--min-tracking-area-ratio`: keeps smaller people boxed in wide CCTV scenes
- lower `--min-area-ratio`: lets smaller people enter selective pose refinement sooner
- lower `--pose-focus-threshold`: sends more tracks into pose analysis
- higher `--pose-focus-seconds`: keeps pose analysis alive longer after a suspicious bbox event
- lower `--event-score-threshold`: more sensitive to a sudden fall event
- lower `--event-drop-threshold`: more sensitive to downward motion
- lower `--event-drop-speed-threshold`: more sensitive to sudden downward speed
- lower `--event-rotation-threshold`: more sensitive to torso rotation
- lower `--event-rotation-speed-threshold`: more sensitive to sudden torso rotation
- higher `--event-latch-seconds`: keeps a strong event alive longer while posture settles
- higher `--streak`: fewer false alerts, slower reaction
- higher `--event-support-threshold`: fewer standing false positives
- lower `--tracker-low-confidence`: cleaner tracking, but weaker recovery after brief confidence drops
- higher `--tracker-proximity-distance`: better recovery when a standing box suddenly turns into a fallen box
- higher `--tracker-max-missed-frames`: more persistent IDs through occlusion, but slower cleanup

## Notes

- This works best on side-view or diagonal CCTV-like angles.
- It can confuse normal lying down, exercise, or crouching with a fall.
- This version now includes stronger transition logic, speed cues, and a short event latch, but it is still much weaker than a dedicated `fall/non-fall` dataset for real deployments.

## Common Commands

Show all options:

```bash
python3 app.py --help
```

Use local model paths:

```bash
python3 app.py --detect-model /absolute/path/to/yolo26n.pt --model /absolute/path/to/yolo26n-pose.pt
```

Make the detector more aggressive for fast falls:

```bash
python3 app.py --streak 6 --event-score-threshold 0.40 --event-drop-threshold 0.12 --event-drop-speed-threshold 0.26 --event-rotation-threshold 14 --event-rotation-speed-threshold 28 --event-latch-seconds 1.5
```

Make the detector more conservative if standing people trigger false alarms:

```bash
python3 app.py --streak 12 --event-score-threshold 0.62 --event-support-threshold 0.38 --event-latch-seconds 0.5
```

For wide CCTV scenes with smaller people:

```bash
python3 app.py --detect-confidence 0.12 --min-tracking-area-ratio 0.002 --min-area-ratio 0.006 --tracker-proximity-distance 2.4 --tracker-min-confirmed-hits 1
```

## Project Structure

```text
yolo-fall-pose-detector/
├── app.py
├── config.py
├── detector.py
├── events.py
├── tracker.py
├── ui.py
├── requirements.txt
├── README.md
└── models/
    ├── .gitkeep
    ├── yolo26n.pt
    └── yolo26n-pose.pt
```
