from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path

from config import AppConfig
from tracker import ByteTrackStyleTracker, DetectionCandidate


TRACK_HISTORY_SIZE = 48
HEAD_IDS = (0, 1, 2, 3, 4)
SHOULDER_IDS = (5, 6)
HIP_IDS = (11, 12)
POSE_EDGES = (
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)
POSE_EDGE_COLORS = (
    (255, 0, 0),
    (255, 0, 0),
    (255, 0, 0),
    (255, 0, 0),
    (255, 0, 0),
    (255, 0, 255),
    (255, 0, 255),
    (255, 0, 255),
    (0, 165, 255),
    (0, 165, 255),
    (0, 165, 255),
    (0, 165, 255),
)
POSE_KEYPOINT_COLORS = (
    (0, 255, 0),
    (0, 255, 0),
    (0, 255, 0),
    (0, 255, 0),
    (0, 255, 0),
    (255, 0, 0),
    (255, 0, 0),
    (255, 0, 0),
    (255, 0, 0),
    (255, 0, 0),
    (255, 0, 0),
    (255, 0, 255),
    (255, 0, 255),
    (0, 165, 255),
    (0, 165, 255),
    (0, 165, 255),
    (0, 165, 255),
)


@dataclass(slots=True)
class PoseSample:
    timestamp: float
    anchor_y: float
    aspect_ratio: float
    torso_angle: float | None
    pose_ratio: float
    box_height: float
    state_score: float
    low_pose_score: float


@dataclass(slots=True)
class PersonTrack:
    track_id: int
    last_seen: float
    samples: deque[PoseSample]
    event_latched_until: float = 0.0
    event_peak_score: float = 0.0


@dataclass(slots=True)
class PersonAssessment:
    bbox: tuple[int, int, int, int]
    center: tuple[float, float]
    box_height: float
    anchor_y: float
    track_id: int
    track_confirmed: bool
    pose_ready: bool
    state_score: float
    temporal_score: float
    score: float
    state_fallen: bool
    fallen: bool
    aspect_ratio: float
    torso_angle: float | None
    pose_ratio: float
    visible_keypoints: int
    drop_distance: float
    drop_speed: float
    rotation_delta: float
    rotation_speed: float
    low_pose_score: float
    support_score: float
    event_latched: bool
    pose_points: tuple[tuple[int, int], ...] | None = None
    pose_mask: tuple[bool, ...] | None = None


@dataclass(slots=True)
class DetectionSummary:
    annotated_frame: object
    target_visible: bool
    fallen_count: int
    strongest_score: float
    assessed_people: int
    status_text: str
    debug_lines: list[str]


class PoseFallDetector:
    def __init__(self, config: AppConfig) -> None:
        from ultralytics import YOLO

        self._config = config
        self._tracks: dict[int, PersonTrack] = {}
        self._tracker = ByteTrackStyleTracker(config)
        Path(config.model_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._model = YOLO(config.model_path)
        if self._model.task != "pose":
            raise ValueError(
                f"Expected a pose model, but '{config.model_path}' reports task='{self._model.task}'."
            )

    def analyze(self, frame) -> DetectionSummary:
        import cv2
        import numpy as np
        import time

        current_time = time.time()
        self._cleanup_tracks(current_time)

        result = self._model.predict(
            frame,
            verbose=False,
            conf=self._config.tracker_low_confidence_threshold,
            imgsz=self._config.inference_size,
        )[0]
        annotated = frame.copy()

        frame_height, frame_width = frame.shape[:2]
        frame_area = float(max(frame_height * frame_width, 1))
        tracking_candidates: list[DetectionCandidate] = []
        detection_meta: dict[int, tuple[tuple[int, int, int, int], float, float, object, object, int]] = {}
        assessments: list[PersonAssessment] = []

        if result.boxes is not None and result.keypoints is not None and len(result.boxes) > 0:
            xyxy_list = result.boxes.xyxy.cpu().tolist()
            confidence_list = result.boxes.conf.cpu().tolist()
            keypoint_xy = result.keypoints.xy.cpu().numpy()
            if result.keypoints.conf is None:
                keypoint_conf = np.ones((len(keypoint_xy), keypoint_xy.shape[1]), dtype=float)
            else:
                keypoint_conf = result.keypoints.conf.cpu().numpy()

            for index, (xyxy, confidence) in enumerate(zip(xyxy_list, confidence_list)):
                if confidence < self._config.tracker_low_confidence_threshold:
                    continue

                x1, y1, x2, y2 = xyxy
                box_width = max(0.0, x2 - x1)
                box_height = max(0.0, y2 - y1)
                area_ratio = (box_width * box_height) / frame_area
                if area_ratio < self._config.min_tracking_area_ratio:
                    continue

                bbox = (
                    int(max(0, x1)),
                    int(max(0, y1)),
                    int(min(frame_width - 1, x2)),
                    int(min(frame_height - 1, y2)),
                )
                visible_mask = keypoint_conf[index] >= self._config.keypoint_confidence_threshold
                visible_keypoints = int(visible_mask.sum())
                detection_meta[index] = (
                    bbox,
                    float(confidence),
                    float(area_ratio),
                    keypoint_xy[index],
                    visible_mask,
                    visible_keypoints,
                )
                tracking_candidates.append(
                    DetectionCandidate(
                        detection_index=index,
                        bbox=(float(x1), float(y1), float(x2), float(y2)),
                        score=float(confidence),
                    )
                )

        assignments = self._tracker.update(tracking_candidates, current_time)
        for assignment in assignments:
            metadata = detection_meta.get(assignment.detection_index)
            if metadata is None:
                continue
            bbox, confidence, area_ratio, keypoints, visible_mask, visible_keypoints = metadata

            if (
                area_ratio >= self._config.min_person_area_ratio
                and confidence >= self._config.person_confidence_threshold
                and visible_keypoints >= self._config.min_visible_keypoints
            ):
                assessment = self._assess_person(
                    frame_width,
                    frame_height,
                    bbox,
                    keypoints,
                    visible_mask,
                    visible_keypoints,
                )
                assessment.track_confirmed = assignment.confirmed
                track = self._get_or_create_track(assignment.track_id, current_time)
                self._apply_temporal_reasoning(track, assessment, current_time)
                track.samples.append(
                    PoseSample(
                        timestamp=current_time,
                        anchor_y=assessment.anchor_y,
                        aspect_ratio=assessment.aspect_ratio,
                        torso_angle=assessment.torso_angle,
                        pose_ratio=assessment.pose_ratio,
                        box_height=assessment.box_height,
                        state_score=assessment.state_score,
                        low_pose_score=assessment.low_pose_score,
                    )
                )
            else:
                assessment = self._tracking_only_assessment(bbox, confidence, visible_keypoints)
                assessment.track_confirmed = assignment.confirmed
                assessment.track_id = assignment.track_id

            assessments.append(assessment)
            self._draw_assessment(annotated, assessment)

        fallen_count = sum(1 for assessment in assessments if assessment.fallen)
        pose_ready_count = sum(1 for assessment in assessments if assessment.pose_ready)
        confirmed_count = sum(
            1 for assessment in assessments if assessment.track_confirmed and assessment.pose_ready
        )
        strongest_score = max((assessment.score for assessment in assessments), default=0.0)
        strongest_temporal = max((assessment.temporal_score for assessment in assessments), default=0.0)
        strongest_latched = any(assessment.event_latched for assessment in assessments)
        status_text = self._status_text(
            fallen_count,
            strongest_score,
            strongest_temporal,
            strongest_latched,
            pose_ready_count,
            len(assessments),
            confirmed_count,
        )
        debug_lines = self._debug_lines(assessments)

        if fallen_count:
            cv2.rectangle(annotated, (0, 0), (frame_width - 1, frame_height - 1), (0, 0, 255), 5)
        elif strongest_temporal >= (self._config.event_score_threshold * 0.75):
            cv2.rectangle(annotated, (0, 0), (frame_width - 1, frame_height - 1), (0, 180, 255), 4)
        elif strongest_score >= (self._config.fall_score_threshold * 0.75):
            cv2.rectangle(annotated, (0, 0), (frame_width - 1, frame_height - 1), (0, 180, 255), 4)

        return DetectionSummary(
            annotated_frame=annotated,
            target_visible=fallen_count > 0,
            fallen_count=fallen_count,
            strongest_score=strongest_score,
            assessed_people=pose_ready_count,
            status_text=status_text,
            debug_lines=debug_lines,
        )

    def _assess_person(
        self,
        frame_width: int,
        frame_height: int,
        bbox: tuple[int, int, int, int],
        keypoint_xy,
        visible_mask,
        visible_keypoints: int,
    ) -> PersonAssessment:
        x1, y1, x2, y2 = bbox
        box_width = max(float(x2 - x1), 1.0)
        box_height = max(float(y2 - y1), 1.0)
        aspect_ratio = box_width / box_height

        visible_points = keypoint_xy[visible_mask]
        x_span = max(float(visible_points[:, 0].max() - visible_points[:, 0].min()), 1.0)
        y_span = max(float(visible_points[:, 1].max() - visible_points[:, 1].min()), 1.0)
        pose_ratio = y_span / x_span

        shoulder_center = self._mean_point(keypoint_xy, visible_mask, SHOULDER_IDS)
        hip_center = self._mean_point(keypoint_xy, visible_mask, HIP_IDS)
        head_center = self._mean_point(keypoint_xy, visible_mask, HEAD_IDS)

        torso_angle = None
        torso_score = 0.0
        if shoulder_center is not None and hip_center is not None:
            dx = abs(shoulder_center[0] - hip_center[0])
            dy = abs(shoulder_center[1] - hip_center[1])
            torso_angle = math.degrees(math.atan2(dy, max(dx, 1e-6)))
            torso_score = max(0.0, min(1.0, 1.0 - (torso_angle / 90.0)))

        aspect_score = max(0.0, min(1.0, (aspect_ratio - 0.8) / 0.9))
        compact_score = max(0.0, min(1.0, (1.8 - pose_ratio) / 1.1))

        anchor_point = hip_center or shoulder_center or head_center
        low_pose_score = 0.0
        anchor_y = (y1 + y2) / 2.0
        if anchor_point is not None:
            anchor_y = anchor_point[1]
            low_pose_score = max(
                0.0,
                min(1.0, ((anchor_point[1] / max(frame_height, 1)) - 0.45) / 0.35),
            )

        state_score = (
            (0.38 * aspect_score)
            + (0.34 * torso_score)
            + (0.18 * compact_score)
            + (0.10 * low_pose_score)
        )

        wide_box = aspect_ratio >= self._config.wide_box_threshold
        compact_pose = pose_ratio <= self._config.compact_pose_ratio_threshold
        flat_torso = torso_angle is not None and torso_angle <= self._config.torso_horizontal_angle_threshold
        head_aligned = False
        if head_center is not None and hip_center is not None:
            head_aligned = abs(head_center[1] - hip_center[1]) <= (box_height * 0.18)

        state_fallen = (
            state_score >= self._config.fall_score_threshold
            and wide_box
            and compact_pose
            and (flat_torso or head_aligned or torso_angle is None)
        )

        return PersonAssessment(
            bbox=bbox,
            center=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
            box_height=box_height,
            anchor_y=anchor_y,
            track_id=-1,
            track_confirmed=False,
            pose_ready=True,
            state_score=state_score,
            temporal_score=0.0,
            score=state_score,
            state_fallen=state_fallen,
            fallen=state_fallen,
            aspect_ratio=aspect_ratio,
            torso_angle=torso_angle,
            pose_ratio=pose_ratio,
            visible_keypoints=visible_keypoints,
            drop_distance=0.0,
            drop_speed=0.0,
            rotation_delta=0.0,
            rotation_speed=0.0,
            low_pose_score=low_pose_score,
            support_score=low_pose_score,
            event_latched=False,
            pose_points=tuple((int(point[0]), int(point[1])) for point in keypoint_xy),
            pose_mask=tuple(bool(value) for value in visible_mask.tolist()),
        )

    def _tracking_only_assessment(
        self,
        bbox: tuple[int, int, int, int],
        detection_confidence: float,
        visible_keypoints: int,
    ) -> PersonAssessment:
        x1, y1, x2, y2 = bbox
        box_width = max(float(x2 - x1), 1.0)
        box_height = max(float(y2 - y1), 1.0)
        return PersonAssessment(
            bbox=bbox,
            center=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
            box_height=box_height,
            anchor_y=(y1 + y2) / 2.0,
            track_id=-1,
            track_confirmed=False,
            pose_ready=False,
            state_score=0.0,
            temporal_score=0.0,
            score=min(0.25, detection_confidence * 0.5),
            state_fallen=False,
            fallen=False,
            aspect_ratio=box_width / box_height,
            torso_angle=None,
            pose_ratio=0.0,
            visible_keypoints=visible_keypoints,
            drop_distance=0.0,
            drop_speed=0.0,
            rotation_delta=0.0,
            rotation_speed=0.0,
            low_pose_score=0.0,
            support_score=0.0,
            event_latched=False,
        )

    def _cleanup_tracks(self, current_time: float) -> None:
        active_track_ids = self._tracker.active_track_ids()
        stale_track_ids = [
            track_id
            for track_id, track in self._tracks.items()
            if track_id not in active_track_ids
            and (current_time - track.last_seen) > self._config.track_timeout_seconds
        ]
        for track_id in stale_track_ids:
            del self._tracks[track_id]

    def _get_or_create_track(self, track_id: int, current_time: float) -> PersonTrack:
        track = self._tracks.get(track_id)
        if track is None:
            track = PersonTrack(
                track_id=track_id,
                last_seen=current_time,
                samples=deque(maxlen=TRACK_HISTORY_SIZE),
            )
            self._tracks[track_id] = track
        track.last_seen = current_time
        return track

    def _apply_temporal_reasoning(
        self,
        track: PersonTrack,
        assessment: PersonAssessment,
        current_time: float,
    ) -> None:
        assessment.track_id = track.track_id
        if not assessment.track_confirmed:
            assessment.temporal_score = 0.0
            assessment.event_latched = False
            assessment.fallen = False
            assessment.score = assessment.state_score * 0.92
            track.event_peak_score *= 0.85
            track.event_latched_until = min(track.event_latched_until, current_time)
            return

        recent_samples = [
            sample
            for sample in track.samples
            if (current_time - sample.timestamp) <= self._config.transition_window_seconds
        ]

        best_event_score = 0.0
        best_drop = 0.0
        best_drop_speed = 0.0
        best_rotation = 0.0
        best_rotation_speed = 0.0
        best_aspect_gain = 0.0
        best_pose_collapse = 0.0

        for sample in recent_samples:
            if not self._is_upright_sample(sample) and not self._is_uprightish_sample(sample):
                continue

            elapsed = max(current_time - sample.timestamp, 1e-3)
            reference_height = max(sample.box_height, assessment.box_height, 1.0)
            drop_distance = max(0.0, (assessment.anchor_y - sample.anchor_y) / reference_height)
            drop_speed = drop_distance / elapsed
            if assessment.torso_angle is not None and sample.torso_angle is not None:
                rotation_delta = max(0.0, sample.torso_angle - assessment.torso_angle)
            else:
                rotation_delta = 0.0
            rotation_speed = rotation_delta / elapsed
            aspect_gain = max(0.0, assessment.aspect_ratio - sample.aspect_ratio)
            pose_collapse = max(0.0, sample.pose_ratio - assessment.pose_ratio)

            drop_score = self._score_metric(drop_distance, self._config.event_drop_distance_threshold)
            drop_speed_score = self._score_metric(drop_speed, self._config.event_drop_speed_threshold)
            rotation_score = self._score_metric(rotation_delta, self._config.event_rotation_delta_threshold)
            rotation_speed_score = self._score_metric(rotation_speed, self._config.event_rotation_speed_threshold)
            aspect_score = self._score_metric(aspect_gain, self._config.event_aspect_gain_threshold)
            collapse_score = self._score_metric(pose_collapse, 0.55)

            event_score = (
                (0.25 * drop_score)
                + (0.25 * drop_speed_score)
                + (0.18 * rotation_score)
                + (0.14 * rotation_speed_score)
                + (0.10 * aspect_score)
                + (0.08 * collapse_score)
            )

            if event_score > best_event_score:
                best_event_score = event_score
                best_drop = drop_distance
                best_drop_speed = drop_speed
                best_rotation = rotation_delta
                best_rotation_speed = rotation_speed
                best_aspect_gain = aspect_gain
                best_pose_collapse = pose_collapse

        support_score = self._support_score(assessment)
        effective_event_score = max(best_event_score, track.event_peak_score * 0.92)
        assessment.temporal_score = effective_event_score
        assessment.drop_distance = best_drop
        assessment.drop_speed = best_drop_speed
        assessment.rotation_delta = best_rotation
        assessment.rotation_speed = best_rotation_speed
        assessment.support_score = support_score

        current_upright = self._is_currently_upright(assessment)
        drop_like = (
            best_drop >= (self._config.event_drop_distance_threshold * 0.80)
            or best_drop_speed >= (self._config.event_drop_speed_threshold * 0.95)
        )
        rotation_like = (
            best_rotation >= (self._config.event_rotation_delta_threshold * 0.90)
            or best_rotation_speed >= (self._config.event_rotation_speed_threshold * 0.90)
        )
        shape_like = (
            best_aspect_gain >= (self._config.event_aspect_gain_threshold * 0.95)
            or best_pose_collapse >= 0.35
            or support_score >= (self._config.event_support_score_threshold * 1.15)
        )

        strong_event = (
            not current_upright
            and effective_event_score >= self._config.event_score_threshold
            and support_score >= self._config.event_support_score_threshold
            and drop_like
            and (rotation_like or shape_like)
        ) or (
            not current_upright
            and effective_event_score >= self._config.strong_event_immediate_threshold
            and drop_like
            and (
                rotation_like
                or shape_like
                or support_score >= (self._config.event_support_score_threshold * 0.9)
            )
        )

        if strong_event:
            track.event_latched_until = max(
                track.event_latched_until,
                current_time + self._config.event_latch_seconds,
            )
            track.event_peak_score = max(effective_event_score, track.event_peak_score)
        else:
            live_latch = current_time <= track.event_latched_until and not current_upright
            track.event_peak_score *= 0.97 if live_latch else 0.92
            if current_upright:
                track.event_latched_until = min(track.event_latched_until, current_time)

        latched_event = (
            current_time <= track.event_latched_until
            and not current_upright
            and (
                support_score >= (self._config.event_support_score_threshold * 0.85)
                or assessment.state_score >= (self._config.fall_score_threshold * 0.90)
                or assessment.low_pose_score >= 0.16
                or assessment.aspect_ratio >= 0.95
            )
        )

        assessment.event_latched = latched_event
        assessment.fallen = assessment.state_fallen or strong_event or latched_event

        settled_confirmation_score = 0.0
        if latched_event or assessment.state_fallen:
            settled_confirmation_score = min(
                1.0,
                (0.44 * assessment.state_score)
                + (0.28 * effective_event_score)
                + (0.18 * support_score)
                + (0.10 * assessment.low_pose_score)
                + (0.08 if assessment.aspect_ratio >= self._config.wide_box_threshold else 0.0)
                + (0.08 if assessment.pose_ratio <= self._config.compact_pose_ratio_threshold else 0.0),
            )

        settled_fall_score = 0.0
        if assessment.state_fallen:
            settled_fall_score = min(
                1.0,
                0.76
                + (0.12 * support_score)
                + (0.08 * assessment.low_pose_score)
                + (0.10 * effective_event_score),
            )
        elif latched_event:
            settled_fall_score = min(
                0.96,
                0.54
                + (0.18 * support_score)
                + (0.10 * assessment.low_pose_score)
                + (0.16 * effective_event_score),
            )

        assessment.score = max(
            assessment.state_score,
            effective_event_score,
            settled_confirmation_score,
            settled_fall_score,
            min(
                1.0,
                (0.35 * assessment.state_score)
                + (0.85 * effective_event_score)
                + (0.20 * support_score)
                + (0.10 if latched_event else 0.0),
            ),
        )

    def _is_upright_sample(self, sample: PoseSample) -> bool:
        if sample.torso_angle is None:
            return False
        return (
            sample.torso_angle >= self._config.upright_torso_angle_threshold
            and sample.aspect_ratio <= 0.95
            and sample.pose_ratio >= 1.45
        )

    def _is_uprightish_sample(self, sample: PoseSample) -> bool:
        if sample.torso_angle is None:
            return False
        return (
            sample.torso_angle >= max(45.0, self._config.upright_torso_angle_threshold - 10.0)
            and sample.aspect_ratio <= 1.10
            and sample.pose_ratio >= 1.20
        )

    def _is_currently_upright(self, assessment: PersonAssessment) -> bool:
        if assessment.torso_angle is None:
            return False
        return (
            assessment.torso_angle >= max(52.0, self._config.upright_torso_angle_threshold - 4.0)
            and assessment.aspect_ratio <= 0.90
            and assessment.pose_ratio >= 1.28
            and assessment.low_pose_score <= 0.22
        )

    def _support_score(self, assessment: PersonAssessment) -> float:
        flat_support = 0.0
        if assessment.torso_angle is not None:
            flat_support = self._score_metric(max(0.0, 60.0 - assessment.torso_angle), 30.0)
        width_support = self._score_metric(max(0.0, assessment.aspect_ratio - 0.72), 0.55)
        compact_support = self._score_metric(max(0.0, 1.95 - assessment.pose_ratio), 0.90)
        return min(
            1.0,
            (0.34 * assessment.low_pose_score)
            + (0.28 * flat_support)
            + (0.22 * width_support)
            + (0.16 * compact_support),
        )

    def _score_metric(self, value: float, threshold: float) -> float:
        if threshold <= 0:
            return 0.0
        return max(0.0, min(1.0, value / threshold))

    def _mean_point(self, keypoint_xy, visible_mask, indices: tuple[int, ...]) -> tuple[float, float] | None:
        selected = [keypoint_xy[index] for index in indices if visible_mask[index]]
        if not selected:
            return None
        mean_x = sum(point[0] for point in selected) / len(selected)
        mean_y = sum(point[1] for point in selected) / len(selected)
        return mean_x, mean_y

    def _draw_assessment(self, frame, assessment: PersonAssessment) -> None:
        import cv2

        x1, y1, x2, y2 = assessment.bbox
        watch_candidate = (
            assessment.temporal_score >= (self._config.event_score_threshold * 0.75)
            or (
                assessment.pose_ready
                and assessment.state_score >= (self._config.fall_score_threshold * 0.82)
            )
        )
        if assessment.fallen:
            color = (0, 0, 255)
            label = "fall"
        elif assessment.event_latched:
            color = (0, 140, 255)
            label = "lock"
        elif watch_candidate:
            color = (0, 180, 255)
            label = "watch"
        elif not assessment.track_confirmed:
            color = (125, 125, 125)
            label = "track?"
        else:
            color = (72, 155, 96)
            label = "stable"

        if assessment.pose_ready:
            self._draw_pose_overlay(frame, assessment)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"#{assessment.track_id} {label} {assessment.score:.2f}"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)[0]
        badge_y = max(0, y1 - 30)
        cv2.rectangle(
            frame,
            (x1, badge_y),
            (x1 + text_size[0] + 14, badge_y + 28),
            color,
            -1,
        )
        cv2.putText(
            frame,
            text,
            (x1 + 7, badge_y + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (255, 255, 255),
            2,
        )

    def _draw_pose_overlay(self, frame, assessment: PersonAssessment) -> None:
        import cv2

        if assessment.pose_points is None or assessment.pose_mask is None:
            return

        for edge_index, (start_index, end_index) in enumerate(POSE_EDGES):
            if not (assessment.pose_mask[start_index] and assessment.pose_mask[end_index]):
                continue
            edge_color = POSE_EDGE_COLORS[edge_index]
            cv2.line(frame, assessment.pose_points[start_index], assessment.pose_points[end_index], edge_color, 3)

        for index, point in enumerate(assessment.pose_points):
            if not assessment.pose_mask[index]:
                continue
            point_color = POSE_KEYPOINT_COLORS[index]
            cv2.circle(frame, point, 4, point_color, -1)

    def _status_text(
        self,
        fallen_count: int,
        strongest_score: float,
        strongest_temporal: float,
        strongest_latched: bool,
        assessed_people: int,
        tracked_people: int,
        confirmed_count: int,
    ) -> str:
        if fallen_count:
            return "FALL SUSPECT"
        if tracked_people == 0:
            return "NO PERSON"
        if assessed_people == 0:
            return "TRACK ONLY"
        if strongest_latched:
            return "EVENT LOCK"
        if strongest_temporal >= (self._config.event_score_threshold * 0.75):
            return "FAST DROP"
        if strongest_score >= (self._config.fall_score_threshold * 0.75):
            return "LOW POSTURE"
        if confirmed_count == 0:
            return "TRACK WARMUP"
        return "NORMAL POSTURE"

    def _debug_lines(self, assessments: list[PersonAssessment]) -> list[str]:
        if not assessments:
            return ["No tracked person yet."]

        lines: list[str] = []
        ranked = sorted(assessments, key=lambda item: item.score, reverse=True)[:3]

        for index, assessment in enumerate(ranked, start=1):
            if not assessment.pose_ready:
                lines.append(
                    f"P{index} id {assessment.track_id} {'C' if assessment.track_confirmed else 'T'} "
                    f"| tracking only | kp {assessment.visible_keypoints}"
                )
                lines.append("Pose quality below assessment threshold.")
                continue

            angle_text = "--" if assessment.torso_angle is None else f"{assessment.torso_angle:.0f}deg"
            lines.append(
                f"P{index} id {assessment.track_id} {'C' if assessment.track_confirmed else 'T'} "
                f"| total {assessment.score:.2f} | state {assessment.state_score:.2f} "
                f"| event {assessment.temporal_score:.2f} | lock {'Y' if assessment.event_latched else 'N'}"
            )
            lines.append(
                f"P{index} drop {assessment.drop_distance:.2f}@{assessment.drop_speed:.2f}/s "
                f"| rot {assessment.rotation_delta:.0f}deg@{assessment.rotation_speed:.0f}/s"
            )
            lines.append(
                f"P{index} torso {angle_text} | pose {assessment.pose_ratio:.2f} "
                f"| support {assessment.support_score:.2f} | kp {assessment.visible_keypoints}"
            )
        return lines
