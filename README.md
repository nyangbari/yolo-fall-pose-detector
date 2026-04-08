# Fall Pose Detector

This branch is the `pose-only` version of the project.

It uses a single Ultralytics pose model:

- `YOLO26 pose` finds people and keypoints in one pass
- an in-project `ByteTrack`-style tracker keeps person IDs stable from pose-model boxes
- fall scoring is based on pose geometry plus short temporal history

This is useful for comparing against the newer `detect + track + selective pose` branch, but it is still a heuristic `fall suspect` detector, not a production-grade safety system.

## Features

- Real-time pose inference from webcam or video file
- Colorful pose skeleton overlay with tracked person boxes
- ByteTrack-inspired tracking on top of pose-model person boxes
- Pose-based fall scoring from torso angle, pose compactness, and low posture
- Temporal transition logic for `standing -> dropping -> low posture`
- Cooldown + streak gating to reduce noisy one-frame alerts
- Jetson CSI camera support

## Requirements

- Python 3.8+
- `ultralytics`
- `numpy`
- `opencv-python` on desktop environments

Default model location:

```text
models/yolo26n-pose.pt
```

If the file is missing, Ultralytics can download it automatically on first run.

## Installation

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

## What Counts As A Fall Suspect

By default the app raises a suspect state when a visible person either:

- stays in a low, horizontal-looking pose for several frames
- or transitions from a more upright pose into a fast downward / flatter posture within a short time window

Useful intuition:

- higher `--wide-box-threshold`: stricter about the person looking horizontal
- lower `--torso-angle-threshold`: stricter about torso flatness
- lower `--compact-pose-threshold`: stricter about compressed vertical posture
- lower `--event-score-threshold`: more sensitive to a sudden fall event
- lower `--event-drop-threshold`: more sensitive to downward motion
- lower `--event-drop-speed-threshold`: more sensitive to sudden downward speed
- lower `--event-rotation-threshold`: more sensitive to torso rotation
- lower `--event-rotation-speed-threshold`: more sensitive to sudden torso rotation
- higher `--event-latch-seconds`: keeps a strong event alive longer while posture settles
- higher `--streak`: fewer false alerts, slower reaction
- higher `--event-support-threshold`: fewer standing false positives
- lower `--min-tracking-area-ratio`: keeps smaller people boxed in wide CCTV scenes
- lower `--min-area-ratio`: lets smaller people enter pose fall assessment sooner

## Notes

- This works best on side-view or diagonal CCTV-like angles.
- It can confuse normal lying down, exercise, or crouching with a fall.
- Compared with the newer detect-based branch, this version relies entirely on pose-model person boxes, so tiny or far-away people may be less stable.

## Common Commands

Show all options:

```bash
python3 app.py --help
```

Use a local model path:

```bash
python3 app.py --model /absolute/path/to/yolo26n-pose.pt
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
python3 app.py --min-tracking-area-ratio 0.0015 --min-area-ratio 0.006 --tracker-min-confirmed-hits 1 --tracker-proximity-distance 2.4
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
    └── yolo26n-pose.pt
```
