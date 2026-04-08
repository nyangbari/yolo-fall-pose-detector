from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
DEFAULT_POSE_MODEL_NAME = "yolo26n-pose.pt"
DEFAULT_DETECT_MODEL_NAME = "yolo26n.pt"
DEFAULT_MODEL_NAME = DEFAULT_POSE_MODEL_NAME
DEFAULT_MODEL_PATH = APP_DIR / "models" / DEFAULT_POSE_MODEL_NAME
DEFAULT_DETECT_MODEL_PATH = APP_DIR / "models" / DEFAULT_DETECT_MODEL_NAME


def resolve_model_path(model_path: str) -> str:
    candidate = Path(model_path).expanduser()
    if candidate.is_absolute():
        return str(candidate)

    search_paths = [
        Path.cwd() / candidate,
        APP_DIR / candidate,
    ]
    if len(candidate.parts) == 1:
        search_paths.append(APP_DIR / "models" / candidate)

    for resolved in search_paths:
        if resolved.exists():
            return str(resolved.resolve())

    if len(candidate.parts) == 1:
        return str((APP_DIR / "models" / candidate).resolve())
    return str((APP_DIR / candidate).resolve())


@dataclass(slots=True)
class AppConfig:
    model_path: str = str(DEFAULT_MODEL_PATH)
    detect_model_path: str = str(DEFAULT_DETECT_MODEL_PATH)
    source: str = "0"
    camera_mode: str = "usb"
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30
    camera_sensor_id: int = 0
    camera_flip_method: int = 0
    camera_retries: int = 5
    inference_size: int = 640
    detect_confidence_threshold: float = 0.15
    person_confidence_threshold: float = 0.35
    keypoint_confidence_threshold: float = 0.45
    min_visible_keypoints: int = 6
    min_tracking_area_ratio: float = 0.002
    min_person_area_ratio: float = 0.008
    pose_crop_padding_ratio: float = 0.20
    pose_focus_event_threshold: float = 0.52
    pose_focus_seconds: float = 0.9
    pose_focus_aspect_threshold: float = 1.12
    bbox_height_collapse_threshold: float = 0.30
    bbox_low_posture_threshold: float = 0.74
    tracker_high_confidence_threshold: float = 0.35
    tracker_low_confidence_threshold: float = 0.10
    tracker_new_track_confidence_threshold: float = 0.35
    tracker_match_iou_threshold: float = 0.35
    tracker_low_match_iou_threshold: float = 0.20
    tracker_unconfirmed_match_iou_threshold: float = 0.45
    tracker_proximity_distance_ratio: float = 2.20
    tracker_max_missed_frames: int = 20
    tracker_min_confirmed_hits: int = 2
    wide_box_threshold: float = 1.05
    torso_horizontal_angle_threshold: float = 42.0
    upright_torso_angle_threshold: float = 58.0
    compact_pose_ratio_threshold: float = 1.45
    fall_score_threshold: float = 0.62
    track_timeout_seconds: float = 1.25
    transition_window_seconds: float = 1.5
    event_drop_distance_threshold: float = 0.16
    event_rotation_delta_threshold: float = 18.0
    event_aspect_gain_threshold: float = 0.12
    event_drop_speed_threshold: float = 0.34
    event_rotation_speed_threshold: float = 40.0
    event_support_score_threshold: float = 0.32
    strong_event_immediate_threshold: float = 0.90
    event_latch_seconds: float = 0.75
    event_score_threshold: float = 0.55
    cooldown_seconds: float = 6.0
    streak_required: int = 10
    history_limit: int = 6
    panel_width: int = 380
    window_name: str = "Pose Fall Guard"


def parse_args() -> AppConfig:
    parser = argparse.ArgumentParser(
        description=(
            "Run a multi-person fall detector that uses YOLO detect for tracking and "
            "selective pose refinement for suspicious people."
        )
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help="Path to a YOLO pose model. Default: models/yolo26n-pose.pt",
    )
    parser.add_argument(
        "--detect-model",
        default=DEFAULT_DETECT_MODEL_NAME,
        help="Path to a YOLO detect model for person tracking. Default: models/yolo26n.pt",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="USB camera index like 0, or a video file path. Ignored when --camera-mode csi.",
    )
    parser.add_argument(
        "--camera-mode",
        choices=("usb", "csi"),
        default="usb",
        help="Camera capture backend. Use csi for Jetson CSI cameras.",
    )
    parser.add_argument("--camera-width", type=int, default=1280, help="Requested capture width.")
    parser.add_argument("--camera-height", type=int, default=720, help="Requested capture height.")
    parser.add_argument("--camera-fps", type=int, default=30, help="Requested capture FPS.")
    parser.add_argument("--camera-sensor-id", type=int, default=0, help="Jetson CSI sensor-id.")
    parser.add_argument(
        "--camera-flip-method",
        type=int,
        default=0,
        help="Jetson nvvidconv flip-method value.",
    )
    parser.add_argument(
        "--camera-retries",
        type=int,
        default=5,
        help="How many times to retry opening a live camera source.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument(
        "--detect-confidence",
        type=float,
        default=0.15,
        help="Minimum person detection confidence before tracking runs.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.35,
        help="Base confidence knob used when selective pose refinement runs.",
    )
    parser.add_argument(
        "--keypoint-confidence",
        type=float,
        default=0.45,
        help="Minimum keypoint confidence to count a joint as visible.",
    )
    parser.add_argument(
        "--min-visible-keypoints",
        type=int,
        default=6,
        help="Minimum number of visible keypoints required to assess a person.",
    )
    parser.add_argument(
        "--min-tracking-area-ratio",
        type=float,
        default=0.002,
        help="Minimum fraction of the frame required to keep a person in tracking overlays.",
    )
    parser.add_argument(
        "--min-area-ratio",
        type=float,
        default=0.008,
        help="Minimum fraction of the frame that a person box must occupy before fall heuristics run.",
    )
    parser.add_argument(
        "--pose-crop-padding",
        type=float,
        default=0.20,
        help="Extra crop padding ratio around a tracked person before selective pose inference.",
    )
    parser.add_argument(
        "--pose-focus-threshold",
        type=float,
        default=0.52,
        help="BBox event score needed before a tracked person enters selective pose analysis.",
    )
    parser.add_argument(
        "--pose-focus-seconds",
        type=float,
        default=0.9,
        help="How long to keep pose analysis active after a suspicious bbox event.",
    )
    parser.add_argument(
        "--pose-focus-aspect-threshold",
        type=float,
        default=1.12,
        help="BBox width/height ratio that can force a track into pose analysis.",
    )
    parser.add_argument(
        "--bbox-height-collapse-threshold",
        type=float,
        default=0.30,
        help="Normalized bbox height collapse needed for a sudden-fall bbox event to saturate.",
    )
    parser.add_argument(
        "--bbox-low-posture-threshold",
        type=float,
        default=0.74,
        help="Normalized bbox bottom position that starts to look like a ground-level posture.",
    )
    parser.add_argument(
        "--tracker-high-confidence",
        type=float,
        default=0.35,
        help="High-confidence threshold for the first tracking association pass.",
    )
    parser.add_argument(
        "--tracker-low-confidence",
        type=float,
        default=0.10,
        help="Low-confidence threshold for the second ByteTrack-style recovery pass.",
    )
    parser.add_argument(
        "--tracker-new-track-confidence",
        type=float,
        default=0.35,
        help="Minimum confidence required to spawn a new person track.",
    )
    parser.add_argument(
        "--tracker-match-iou",
        type=float,
        default=0.35,
        help="IoU threshold for high-confidence track matching.",
    )
    parser.add_argument(
        "--tracker-low-match-iou",
        type=float,
        default=0.20,
        help="IoU threshold for recovering tracks from low-confidence detections.",
    )
    parser.add_argument(
        "--tracker-unconfirmed-match-iou",
        type=float,
        default=0.45,
        help="IoU threshold for matching tentative tracks with high-confidence detections.",
    )
    parser.add_argument(
        "--tracker-proximity-distance",
        type=float,
        default=2.20,
        help="Fallback center-distance threshold, in body heights, for abrupt posture-change re-matching.",
    )
    parser.add_argument(
        "--tracker-max-missed-frames",
        type=int,
        default=20,
        help="How many consecutive frames a confirmed person track may go unmatched before removal.",
    )
    parser.add_argument(
        "--tracker-min-confirmed-hits",
        type=int,
        default=2,
        help="How many matches a new person track needs before it becomes confirmed.",
    )
    parser.add_argument(
        "--wide-box-threshold",
        type=float,
        default=1.05,
        help="BBox width/height ratio that starts to look like a lying pose.",
    )
    parser.add_argument(
        "--torso-angle-threshold",
        type=float,
        default=42.0,
        help="Maximum shoulder-to-hip angle from horizontal for a likely fallen pose.",
    )
    parser.add_argument(
        "--upright-torso-angle-threshold",
        type=float,
        default=58.0,
        help="Minimum torso angle that counts as an upright reference pose.",
    )
    parser.add_argument(
        "--compact-pose-threshold",
        type=float,
        default=1.45,
        help="Maximum vertical/horizontal keypoint span ratio for a compact lying pose.",
    )
    parser.add_argument(
        "--fall-score-threshold",
        type=float,
        default=0.62,
        help="Composite score needed before a person counts as a fall suspect.",
    )
    parser.add_argument(
        "--track-timeout",
        type=float,
        default=1.25,
        help="Seconds before an unmatched person track is discarded.",
    )
    parser.add_argument(
        "--transition-window",
        type=float,
        default=1.5,
        help="How far back to look for an upright-to-fall transition.",
    )
    parser.add_argument(
        "--event-drop-threshold",
        type=float,
        default=0.16,
        help="Normalized downward body movement needed for the event score to saturate.",
    )
    parser.add_argument(
        "--event-rotation-threshold",
        type=float,
        default=18.0,
        help="Torso angle decrease toward horizontal needed for the event score to saturate.",
    )
    parser.add_argument(
        "--event-aspect-threshold",
        type=float,
        default=0.12,
        help="BBox aspect-ratio increase needed for the event score to saturate.",
    )
    parser.add_argument(
        "--event-drop-speed-threshold",
        type=float,
        default=0.34,
        help="Normalized downward speed needed for the event score to saturate.",
    )
    parser.add_argument(
        "--event-rotation-speed-threshold",
        type=float,
        default=40.0,
        help="Torso angle speed toward horizontal needed for the event score to saturate.",
    )
    parser.add_argument(
        "--event-support-threshold",
        type=float,
        default=0.32,
        help="Current low-posture support required after a drop event unless the event is very strong.",
    )
    parser.add_argument(
        "--strong-event-immediate-threshold",
        type=float,
        default=0.90,
        help="Very strong event score that can trigger immediately with little posture confirmation.",
    )
    parser.add_argument(
        "--event-latch-seconds",
        type=float,
        default=0.75,
        help="How long to keep a strong drop event alive while posture settles.",
    )
    parser.add_argument(
        "--event-score-threshold",
        type=float,
        default=0.55,
        help="Temporal event score needed before a rapid drop counts as a fall suspect.",
    )
    parser.add_argument("--cooldown", type=float, default=6.0, help="Seconds between alerts.")
    parser.add_argument(
        "--streak",
        type=int,
        default=10,
        help="Consecutive suspect frames required before alerting.",
    )
    args = parser.parse_args()

    return AppConfig(
        model_path=resolve_model_path(args.model),
        detect_model_path=resolve_model_path(args.detect_model),
        source=args.source,
        camera_mode=args.camera_mode,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        camera_fps=args.camera_fps,
        camera_sensor_id=args.camera_sensor_id,
        camera_flip_method=args.camera_flip_method,
        camera_retries=args.camera_retries,
        inference_size=args.imgsz,
        detect_confidence_threshold=args.detect_confidence,
        person_confidence_threshold=args.confidence,
        keypoint_confidence_threshold=args.keypoint_confidence,
        min_visible_keypoints=args.min_visible_keypoints,
        min_tracking_area_ratio=args.min_tracking_area_ratio,
        min_person_area_ratio=args.min_area_ratio,
        pose_crop_padding_ratio=args.pose_crop_padding,
        pose_focus_event_threshold=args.pose_focus_threshold,
        pose_focus_seconds=args.pose_focus_seconds,
        pose_focus_aspect_threshold=args.pose_focus_aspect_threshold,
        bbox_height_collapse_threshold=args.bbox_height_collapse_threshold,
        bbox_low_posture_threshold=args.bbox_low_posture_threshold,
        tracker_high_confidence_threshold=args.tracker_high_confidence,
        tracker_low_confidence_threshold=args.tracker_low_confidence,
        tracker_new_track_confidence_threshold=args.tracker_new_track_confidence,
        tracker_match_iou_threshold=args.tracker_match_iou,
        tracker_low_match_iou_threshold=args.tracker_low_match_iou,
        tracker_unconfirmed_match_iou_threshold=args.tracker_unconfirmed_match_iou,
        tracker_proximity_distance_ratio=args.tracker_proximity_distance,
        tracker_max_missed_frames=args.tracker_max_missed_frames,
        tracker_min_confirmed_hits=args.tracker_min_confirmed_hits,
        wide_box_threshold=args.wide_box_threshold,
        torso_horizontal_angle_threshold=args.torso_angle_threshold,
        upright_torso_angle_threshold=args.upright_torso_angle_threshold,
        compact_pose_ratio_threshold=args.compact_pose_threshold,
        fall_score_threshold=args.fall_score_threshold,
        track_timeout_seconds=args.track_timeout,
        transition_window_seconds=args.transition_window,
        event_drop_distance_threshold=args.event_drop_threshold,
        event_rotation_delta_threshold=args.event_rotation_threshold,
        event_aspect_gain_threshold=args.event_aspect_threshold,
        event_drop_speed_threshold=args.event_drop_speed_threshold,
        event_rotation_speed_threshold=args.event_rotation_speed_threshold,
        event_support_score_threshold=args.event_support_threshold,
        strong_event_immediate_threshold=args.strong_event_immediate_threshold,
        event_latch_seconds=args.event_latch_seconds,
        event_score_threshold=args.event_score_threshold,
        cooldown_seconds=args.cooldown,
        streak_required=args.streak,
    )
