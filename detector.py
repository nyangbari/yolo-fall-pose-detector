from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path

from config import AppConfig
from tracker import ByteTrackStyleTracker, DetectionCandidate


TRACK_HISTORY_SIZE = 48
DETECT_PERSON_CLASS_ID = 0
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
class BoxSample:
    timestamp: float
    center_y: float
    bottom_y: float
    aspect_ratio: float
    box_height: float
    area_ratio: float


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
    box_samples: deque[BoxSample]
    pose_samples: deque[PoseSample]
    pose_focus_until: float = 0.0
    event_latched_until: float = 0.0
    bbox_event_peak: float = 0.0
    pose_event_peak: float = 0.0


@dataclass(slots=True)
class PersonAssessment:
    bbox: tuple[int, int, int, int]
    center: tuple[float, float]
    box_height: float
    bottom_y: float
    anchor_y: float
    area_ratio: float
    track_id: int
    track_confirmed: bool
    pose_ready: bool
    pose_focus: bool
    bbox_score: float
    temporal_score: float
    score: float
    state_score: float
    state_fallen: bool
    fallen: bool
    aspect_ratio: float
    torso_angle: float | None
    pose_ratio: float
    visible_keypoints: int
    bbox_drop_distance: float
    bbox_drop_speed: float
    bbox_aspect_gain: float
    bbox_height_collapse: float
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
        Path(config.detect_model_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)

        self._pose_model = YOLO(config.model_path)
        if self._pose_model.task != "pose":
            raise ValueError(
                f"Expected a pose model, but '{config.model_path}' reports task='{self._pose_model.task}'."
            )

        self._detect_model = YOLO(config.detect_model_path)
        if self._detect_model.task != "detect":
            raise ValueError(
                f"Expected a detect model, but '{config.detect_model_path}' reports task='{self._detect_model.task}'."
            )

    def analyze(self, frame) -> DetectionSummary:
        import cv2
        import time

        current_time = time.time()
        self._cleanup_tracks(current_time)

        detect_result = self._detect_model.predict(
            frame,
            verbose=False,
            conf=self._config.detect_confidence_threshold,
            imgsz=self._config.inference_size,
            classes=[DETECT_PERSON_CLASS_ID],
        )[0]

        annotated = frame.copy()
        frame_height, frame_width = frame.shape[:2]
        frame_area = float(max(frame_height * frame_width, 1))

        detection_meta: dict[int, tuple[tuple[int, int, int, int], float, float]] = {}
        tracking_candidates: list[DetectionCandidate] = []

        if detect_result.boxes is not None and len(detect_result.boxes) > 0:
            xyxy_list = detect_result.boxes.xyxy.cpu().tolist()
            confidence_list = detect_result.boxes.conf.cpu().tolist()
            cls_list = detect_result.boxes.cls.cpu().tolist()

            for index, (xyxy, confidence, cls_id) in enumerate(zip(xyxy_list, confidence_list, cls_list)):
                if int(cls_id) != DETECT_PERSON_CLASS_ID:
                    continue
                if confidence < self._config.tracker_low_confidence_threshold:
                    continue

                x1, y1, x2, y2 = xyxy
                box_width = max(0.0, x2 - x1)
                box_height = max(0.0, y2 - y1)
                area_ratio = (box_width * box_height) / frame_area
                if area_ratio < self._config.min_tracking_area_ratio:
                    continue

                clipped_bbox = (
                    int(max(0, x1)),
                    int(max(0, y1)),
                    int(min(frame_width - 1, x2)),
                    int(min(frame_height - 1, y2)),
                )
                detection_meta[index] = (clipped_bbox, float(confidence), float(area_ratio))
                tracking_candidates.append(
                    DetectionCandidate(
                        detection_index=index,
                        bbox=(float(x1), float(y1), float(x2), float(y2)),
                        score=float(confidence),
                    )
                )

        assignments = self._tracker.update(tracking_candidates, current_time)
        assessments: list[PersonAssessment] = []

        for assignment in assignments:
            metadata = detection_meta.get(assignment.detection_index)
            if metadata is None:
                continue

            bbox, confidence, area_ratio = metadata
            track = self._get_or_create_track(assignment.track_id, current_time)
            assessment = self._build_tracking_assessment(
                bbox,
                confidence,
                area_ratio,
                assignment.track_id,
                assignment.confirmed,
            )

            self._apply_bbox_reasoning(track, assessment, current_time, frame_height)

            if self._should_run_pose(track, assessment, current_time):
                pose_assessment = self._run_pose_assessment(frame, assessment)
                if pose_assessment is not None:
                    pose_assessment.track_id = assignment.track_id
                    pose_assessment.track_confirmed = assignment.confirmed
                    pose_assessment.pose_focus = True
                    pose_assessment.bbox_score = assessment.bbox_score
                    pose_assessment.bbox_drop_distance = assessment.bbox_drop_distance
                    pose_assessment.bbox_drop_speed = assessment.bbox_drop_speed
                    pose_assessment.bbox_aspect_gain = assessment.bbox_aspect_gain
                    pose_assessment.bbox_height_collapse = assessment.bbox_height_collapse
                    self._apply_pose_temporal_reasoning(track, pose_assessment, current_time)
                    track.pose_samples.append(
                        PoseSample(
                            timestamp=current_time,
                            anchor_y=pose_assessment.anchor_y,
                            aspect_ratio=pose_assessment.aspect_ratio,
                            torso_angle=pose_assessment.torso_angle,
                            pose_ratio=pose_assessment.pose_ratio,
                            box_height=pose_assessment.box_height,
                            state_score=pose_assessment.state_score,
                            low_pose_score=pose_assessment.low_pose_score,
                        )
                    )
                    assessment = pose_assessment
                else:
                    assessment.pose_focus = True
                    assessment.temporal_score = max(
                        assessment.temporal_score,
                        track.pose_event_peak * 0.90,
                    )
                    assessment.score = max(assessment.score, assessment.temporal_score)

            assessments.append(assessment)
            self._draw_assessment(annotated, assessment)

        fallen_count = sum(1 for assessment in assessments if assessment.fallen)
        suspicious_count = sum(
            1
            for assessment in assessments
            if assessment.pose_focus or assessment.temporal_score >= (self._config.pose_focus_event_threshold * 0.85)
        )
        confirmed_count = sum(1 for assessment in assessments if assessment.track_confirmed)
        strongest_score = max((assessment.score for assessment in assessments), default=0.0)
        status_text = self._status_text(fallen_count, suspicious_count, confirmed_count, len(assessments))
        debug_lines = self._debug_lines(assessments)

        if fallen_count:
            cv2.rectangle(annotated, (0, 0), (frame_width - 1, frame_height - 1), (0, 0, 255), 5)
        elif suspicious_count:
            cv2.rectangle(annotated, (0, 0), (frame_width - 1, frame_height - 1), (0, 180, 255), 4)

        return DetectionSummary(
            annotated_frame=annotated,
            target_visible=fallen_count > 0,
            fallen_count=fallen_count,
            strongest_score=strongest_score,
            assessed_people=len(assessments),
            status_text=status_text,
            debug_lines=debug_lines,
        )

    def _build_tracking_assessment(
        self,
        bbox: tuple[int, int, int, int],
        confidence: float,
        area_ratio: float,
        track_id: int,
        track_confirmed: bool,
    ) -> PersonAssessment:
        x1, y1, x2, y2 = bbox
        box_width = max(float(x2 - x1), 1.0)
        box_height = max(float(y2 - y1), 1.0)
        return PersonAssessment(
            bbox=bbox,
            center=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
            box_height=box_height,
            bottom_y=float(y2),
            anchor_y=(y1 + y2) / 2.0,
            area_ratio=area_ratio,
            track_id=track_id,
            track_confirmed=track_confirmed,
            pose_ready=False,
            pose_focus=False,
            bbox_score=0.0,
            temporal_score=0.0,
            score=min(0.20, confidence * 0.35),
            state_score=0.0,
            state_fallen=False,
            fallen=False,
            aspect_ratio=box_width / box_height,
            torso_angle=None,
            pose_ratio=0.0,
            visible_keypoints=0,
            bbox_drop_distance=0.0,
            bbox_drop_speed=0.0,
            bbox_aspect_gain=0.0,
            bbox_height_collapse=0.0,
            drop_distance=0.0,
            drop_speed=0.0,
            rotation_delta=0.0,
            rotation_speed=0.0,
            low_pose_score=0.0,
            support_score=0.0,
            event_latched=False,
        )

    def _run_pose_assessment(self, frame, base: PersonAssessment) -> PersonAssessment | None:
        import numpy as np

        crop_x1, crop_y1, crop_x2, crop_y2 = self._expanded_crop(base.bbox, frame.shape[1], frame.shape[0])
        if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
            return None

        crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
        if crop.size == 0:
            return None

        pose_result = self._pose_model.predict(
            crop,
            verbose=False,
            conf=max(0.05, self._config.person_confidence_threshold * 0.5),
            imgsz=self._config.inference_size,
        )[0]
        selected_index = self._select_pose_instance(pose_result, base.bbox, crop_x1, crop_y1)
        if selected_index is None or pose_result.keypoints is None:
            return None

        keypoint_xy = pose_result.keypoints.xy[selected_index].cpu().numpy()
        keypoint_xy[:, 0] += crop_x1
        keypoint_xy[:, 1] += crop_y1

        if pose_result.keypoints.conf is None:
            keypoint_conf = np.ones(keypoint_xy.shape[0], dtype=float)
        else:
            keypoint_conf = pose_result.keypoints.conf[selected_index].cpu().numpy()

        visible_mask = keypoint_conf >= self._config.keypoint_confidence_threshold
        visible_keypoints = int(visible_mask.sum())
        if visible_keypoints < self._config.min_visible_keypoints:
            return None

        return self._assess_pose(
            frame.shape[1],
            frame.shape[0],
            base,
            keypoint_xy,
            visible_mask,
            visible_keypoints,
        )

    def _assess_pose(
        self,
        frame_width: int,
        frame_height: int,
        base: PersonAssessment,
        keypoint_xy,
        visible_mask,
        visible_keypoints: int,
    ) -> PersonAssessment:
        x1, y1, x2, y2 = base.bbox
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

        aspect_score = max(0.0, min(1.0, (aspect_ratio - 0.78) / 0.82))
        compact_score = max(0.0, min(1.0, (1.85 - pose_ratio) / 1.15))

        anchor_point = hip_center or shoulder_center or head_center
        anchor_y = base.anchor_y
        low_pose_score = self._bbox_low_posture_score(base.bottom_y / max(frame_height, 1))
        if anchor_point is not None:
            anchor_y = anchor_point[1]
            low_pose_score = max(
                low_pose_score,
                max(0.0, min(1.0, ((anchor_point[1] / max(frame_height, 1)) - 0.46) / 0.32)),
            )

        state_score = (
            (0.34 * aspect_score)
            + (0.30 * torso_score)
            + (0.20 * compact_score)
            + (0.16 * low_pose_score)
        )

        wide_box = aspect_ratio >= self._config.wide_box_threshold
        compact_pose = pose_ratio <= self._config.compact_pose_ratio_threshold
        flat_torso = torso_angle is not None and torso_angle <= self._config.torso_horizontal_angle_threshold
        head_aligned = False
        if head_center is not None and hip_center is not None:
            head_aligned = abs(head_center[1] - hip_center[1]) <= (box_height * 0.18)

        state_fallen = (
            state_score >= self._config.fall_score_threshold
            and (wide_box or compact_pose or low_pose_score >= 0.35)
            and (flat_torso or head_aligned or pose_ratio <= 1.20)
        )

        return PersonAssessment(
            bbox=base.bbox,
            center=base.center,
            box_height=base.box_height,
            bottom_y=base.bottom_y,
            anchor_y=anchor_y,
            area_ratio=base.area_ratio,
            track_id=base.track_id,
            track_confirmed=base.track_confirmed,
            pose_ready=True,
            pose_focus=True,
            bbox_score=base.bbox_score,
            temporal_score=base.temporal_score,
            score=max(base.score, state_score),
            state_score=state_score,
            state_fallen=state_fallen,
            fallen=state_fallen,
            aspect_ratio=aspect_ratio,
            torso_angle=torso_angle,
            pose_ratio=pose_ratio,
            visible_keypoints=visible_keypoints,
            bbox_drop_distance=base.bbox_drop_distance,
            bbox_drop_speed=base.bbox_drop_speed,
            bbox_aspect_gain=base.bbox_aspect_gain,
            bbox_height_collapse=base.bbox_height_collapse,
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

    def _apply_bbox_reasoning(
        self,
        track: PersonTrack,
        assessment: PersonAssessment,
        current_time: float,
        frame_height: int,
    ) -> None:
        recent_samples = [
            sample
            for sample in track.box_samples
            if (current_time - sample.timestamp) <= self._config.transition_window_seconds
        ]

        low_box_score = self._bbox_low_posture_score(assessment.bottom_y / max(frame_height, 1))
        best_event_score = 0.0
        best_drop = 0.0
        best_drop_speed = 0.0
        best_aspect_gain = 0.0
        best_height_collapse = 0.0

        for sample in recent_samples:
            if not self._is_upright_box(sample):
                continue

            elapsed = max(current_time - sample.timestamp, 1e-3)
            reference_height = max(sample.box_height, assessment.box_height, 1.0)
            bottom_drop = max(0.0, (assessment.bottom_y - sample.bottom_y) / reference_height)
            center_drop = max(0.0, (assessment.center[1] - sample.center_y) / reference_height)
            drop_distance = max(bottom_drop, center_drop * 0.85)
            drop_speed = drop_distance / elapsed
            aspect_gain = max(0.0, assessment.aspect_ratio - sample.aspect_ratio)
            height_collapse = max(0.0, (sample.box_height - assessment.box_height) / max(sample.box_height, 1.0))

            drop_score = self._score_metric(drop_distance, self._config.event_drop_distance_threshold)
            drop_speed_score = self._score_metric(drop_speed, self._config.event_drop_speed_threshold)
            aspect_score = self._score_metric(aspect_gain, self._config.event_aspect_gain_threshold)
            height_score = self._score_metric(
                height_collapse,
                self._config.bbox_height_collapse_threshold,
            )

            event_score = (
                (0.34 * drop_score)
                + (0.24 * drop_speed_score)
                + (0.20 * aspect_score)
                + (0.14 * height_score)
                + (0.08 * low_box_score)
            )

            if event_score > best_event_score:
                best_event_score = event_score
                best_drop = drop_distance
                best_drop_speed = drop_speed
                best_aspect_gain = aspect_gain
                best_height_collapse = height_collapse

        suspicious_shape = (
            assessment.aspect_ratio >= self._config.pose_focus_aspect_threshold
            or best_height_collapse >= (self._config.bbox_height_collapse_threshold * 0.85)
        )
        if best_event_score >= self._config.pose_focus_event_threshold or (suspicious_shape and low_box_score >= 0.12):
            track.pose_focus_until = max(
                track.pose_focus_until,
                current_time + self._config.pose_focus_seconds,
            )

        if current_time <= track.pose_focus_until:
            track.bbox_event_peak = max(best_event_score, track.bbox_event_peak * 0.97)
        else:
            track.bbox_event_peak *= 0.90

        effective_bbox_score = max(best_event_score, track.bbox_event_peak * 0.92)
        assessment.pose_focus = current_time <= track.pose_focus_until
        assessment.bbox_score = effective_bbox_score
        assessment.temporal_score = effective_bbox_score
        assessment.score = max(assessment.score, effective_bbox_score)
        assessment.low_pose_score = max(assessment.low_pose_score, low_box_score)
        assessment.bbox_drop_distance = best_drop
        assessment.bbox_drop_speed = best_drop_speed
        assessment.bbox_aspect_gain = best_aspect_gain
        assessment.bbox_height_collapse = best_height_collapse

        track.box_samples.append(
            BoxSample(
                timestamp=current_time,
                center_y=assessment.center[1],
                bottom_y=assessment.bottom_y,
                aspect_ratio=assessment.aspect_ratio,
                box_height=assessment.box_height,
                area_ratio=assessment.area_ratio,
            )
        )

    def _apply_pose_temporal_reasoning(
        self,
        track: PersonTrack,
        assessment: PersonAssessment,
        current_time: float,
    ) -> None:
        if not assessment.track_confirmed:
            assessment.temporal_score = max(assessment.temporal_score, assessment.bbox_score)
            assessment.score = max(assessment.score, assessment.temporal_score * 0.92)
            assessment.fallen = False
            assessment.event_latched = False
            track.pose_event_peak *= 0.85
            return

        recent_samples = [
            sample
            for sample in track.pose_samples
            if (current_time - sample.timestamp) <= self._config.transition_window_seconds
        ]

        best_event_score = 0.0
        best_drop = 0.0
        best_drop_speed = 0.0
        best_rotation = 0.0
        best_rotation_speed = 0.0

        for sample in recent_samples:
            if not self._is_upright_pose(sample) and not self._is_uprightish_pose(sample):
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
                (0.24 * drop_score)
                + (0.22 * drop_speed_score)
                + (0.20 * rotation_score)
                + (0.14 * rotation_speed_score)
                + (0.10 * aspect_score)
                + (0.10 * collapse_score)
            )

            if event_score > best_event_score:
                best_event_score = event_score
                best_drop = drop_distance
                best_drop_speed = drop_speed
                best_rotation = rotation_delta
                best_rotation_speed = rotation_speed

        support_score = self._support_score(assessment)
        effective_event_score = max(
            best_event_score,
            track.pose_event_peak * 0.92,
            assessment.bbox_score * 0.96,
        )

        assessment.temporal_score = max(assessment.temporal_score, effective_event_score)
        assessment.drop_distance = best_drop
        assessment.drop_speed = best_drop_speed
        assessment.rotation_delta = best_rotation
        assessment.rotation_speed = best_rotation_speed
        assessment.support_score = support_score

        current_upright = self._is_currently_upright(assessment)
        drop_like = (
            best_drop >= (self._config.event_drop_distance_threshold * 0.75)
            or best_drop_speed >= (self._config.event_drop_speed_threshold * 0.90)
            or assessment.bbox_drop_distance >= (self._config.event_drop_distance_threshold * 0.85)
        )
        rotation_like = (
            best_rotation >= (self._config.event_rotation_delta_threshold * 0.85)
            or best_rotation_speed >= (self._config.event_rotation_speed_threshold * 0.85)
        )
        shape_like = (
            assessment.bbox_aspect_gain >= (self._config.event_aspect_gain_threshold * 0.90)
            or assessment.bbox_height_collapse >= (self._config.bbox_height_collapse_threshold * 0.90)
            or support_score >= (self._config.event_support_score_threshold * 1.05)
            or assessment.state_fallen
        )

        strong_event = (
            not current_upright
            and effective_event_score >= self._config.event_score_threshold
            and drop_like
            and (rotation_like or shape_like)
        )

        if strong_event:
            track.event_latched_until = max(
                track.event_latched_until,
                current_time + self._config.event_latch_seconds,
            )
            track.pose_event_peak = max(effective_event_score, track.pose_event_peak)
        else:
            live_latch = current_time <= track.event_latched_until and not current_upright
            track.pose_event_peak *= 0.97 if live_latch else 0.92
            if current_upright:
                track.event_latched_until = min(track.event_latched_until, current_time)

        latched_event = (
            current_time <= track.event_latched_until
            and not current_upright
            and (
                support_score >= (self._config.event_support_score_threshold * 0.80)
                or assessment.state_fallen
                or assessment.low_pose_score >= 0.18
            )
        )

        assessment.event_latched = latched_event
        assessment.fallen = (
            (
                assessment.state_fallen
                and (
                    assessment.bbox_score >= (self._config.pose_focus_event_threshold * 0.75)
                    or latched_event
                    or effective_event_score >= (self._config.event_score_threshold * 0.75)
                )
            )
            or strong_event
            or latched_event
        )

        settled_fall_score = 0.0
        if assessment.state_fallen:
            settled_fall_score = min(
                1.0,
                0.72
                + (0.10 * support_score)
                + (0.08 * assessment.low_pose_score)
                + (0.10 * effective_event_score)
                + (0.06 * assessment.bbox_score),
            )
        elif latched_event:
            settled_fall_score = min(
                0.94,
                0.50
                + (0.16 * support_score)
                + (0.12 * effective_event_score)
                + (0.10 * assessment.bbox_score),
            )

        assessment.score = max(
            assessment.score,
            assessment.state_score,
            assessment.bbox_score,
            effective_event_score,
            settled_fall_score,
            min(
                1.0,
                (0.24 * assessment.state_score)
                + (0.44 * effective_event_score)
                + (0.18 * support_score)
                + (0.14 * assessment.bbox_score),
            ),
        )

    def _should_run_pose(
        self,
        track: PersonTrack,
        assessment: PersonAssessment,
        current_time: float,
    ) -> bool:
        suspicious_now = (
            assessment.bbox_score >= self._config.pose_focus_event_threshold
            or assessment.aspect_ratio >= self._config.pose_focus_aspect_threshold
            or assessment.bbox_height_collapse >= (self._config.bbox_height_collapse_threshold * 0.90)
        )
        if suspicious_now:
            track.pose_focus_until = max(
                track.pose_focus_until,
                current_time + self._config.pose_focus_seconds,
            )

        if current_time <= track.event_latched_until or track.pose_event_peak >= (self._config.event_score_threshold * 0.75):
            track.pose_focus_until = max(track.pose_focus_until, current_time + 0.5)

        assessment.pose_focus = current_time <= track.pose_focus_until
        return assessment.pose_focus and assessment.area_ratio >= self._config.min_person_area_ratio

    def _expanded_crop(
        self,
        bbox: tuple[int, int, int, int],
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = bbox
        pad_x = int((x2 - x1) * self._config.pose_crop_padding_ratio)
        pad_y = int((y2 - y1) * self._config.pose_crop_padding_ratio)
        return (
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(frame_width, x2 + pad_x),
            min(frame_height, y2 + pad_y),
        )

    def _select_pose_instance(self, pose_result, target_bbox, crop_x1: int, crop_y1: int) -> int | None:
        if pose_result.boxes is None or pose_result.keypoints is None or len(pose_result.boxes) == 0:
            return None

        xyxy_list = pose_result.boxes.xyxy.cpu().tolist()
        confidence_list = pose_result.boxes.conf.cpu().tolist()
        best_index = None
        best_score = -1.0

        for index, (xyxy, confidence) in enumerate(zip(xyxy_list, confidence_list)):
            global_bbox = (
                float(xyxy[0] + crop_x1),
                float(xyxy[1] + crop_y1),
                float(xyxy[2] + crop_x1),
                float(xyxy[3] + crop_y1),
            )
            iou = self._bbox_iou(target_bbox, global_bbox)
            score = (1.70 * iou) + (0.30 * float(confidence))
            if score > best_score:
                best_score = score
                best_index = index

        return best_index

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
                box_samples=deque(maxlen=TRACK_HISTORY_SIZE),
                pose_samples=deque(maxlen=TRACK_HISTORY_SIZE),
            )
            self._tracks[track_id] = track
        track.last_seen = current_time
        return track

    def _is_upright_box(self, sample: BoxSample) -> bool:
        return sample.aspect_ratio <= 0.82 and sample.box_height >= 40.0

    def _is_upright_pose(self, sample: PoseSample) -> bool:
        if sample.torso_angle is None:
            return False
        return (
            sample.torso_angle >= self._config.upright_torso_angle_threshold
            and sample.aspect_ratio <= 0.95
            and sample.pose_ratio >= 1.45
        )

    def _is_uprightish_pose(self, sample: PoseSample) -> bool:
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
            and assessment.aspect_ratio <= 0.92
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

    def _bbox_low_posture_score(self, normalized_bottom_y: float) -> float:
        return max(
            0.0,
            min(
                1.0,
                (normalized_bottom_y - self._config.bbox_low_posture_threshold) / 0.16,
            ),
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
            assessment.bbox_score >= (self._config.pose_focus_event_threshold * 0.95)
            or assessment.temporal_score >= (self._config.pose_focus_event_threshold * 0.95)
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
        suspicious_count: int,
        confirmed_count: int,
        tracked_people: int,
    ) -> str:
        if fallen_count:
            return "FALL SUSPECT"
        if tracked_people == 0:
            return "NO PERSON"
        if suspicious_count:
            return "CHECK POSE"
        if confirmed_count == 0:
            return "TRACK WARMUP"
        return "PEOPLE TRACKED"

    def _debug_lines(self, assessments: list[PersonAssessment]) -> list[str]:
        if not assessments:
            return ["No tracked person yet."]

        lines: list[str] = []
        ranked = sorted(
            assessments,
            key=lambda item: max(item.score, item.bbox_score, item.temporal_score),
            reverse=True,
        )[:3]

        for index, assessment in enumerate(ranked, start=1):
            lines.append(
                f"P{index} id {assessment.track_id} {'C' if assessment.track_confirmed else 'T'} "
                f"| bbox {assessment.bbox_score:.2f} | total {assessment.score:.2f} "
                f"| focus {'Y' if assessment.pose_focus else 'N'}"
            )
            lines.append(
                f"P{index} drop {assessment.bbox_drop_distance:.2f}@{assessment.bbox_drop_speed:.2f}/s "
                f"| shape +{assessment.bbox_aspect_gain:.2f} | collapse {assessment.bbox_height_collapse:.2f}"
            )
            if not assessment.pose_ready:
                lines.append("Pose skipped for this track.")
                continue
            angle_text = "--" if assessment.torso_angle is None else f"{assessment.torso_angle:.0f}deg"
            lines.append(
                f"P{index} torso {angle_text} | pose {assessment.pose_ratio:.2f} "
                f"| support {assessment.support_score:.2f} | kp {assessment.visible_keypoints}"
            )
        return lines

    def _bbox_iou(
        self,
        first_bbox: tuple[int, int, int, int] | tuple[float, float, float, float],
        second_bbox: tuple[int, int, int, int] | tuple[float, float, float, float],
    ) -> float:
        x1 = max(first_bbox[0], second_bbox[0])
        y1 = max(first_bbox[1], second_bbox[1])
        x2 = min(first_bbox[2], second_bbox[2])
        y2 = min(first_bbox[3], second_bbox[3])

        intersection_width = max(0.0, x2 - x1)
        intersection_height = max(0.0, y2 - y1)
        intersection_area = intersection_width * intersection_height
        if intersection_area <= 0.0:
            return 0.0

        first_area = max(0.0, first_bbox[2] - first_bbox[0]) * max(0.0, first_bbox[3] - first_bbox[1])
        second_area = max(0.0, second_bbox[2] - second_bbox[0]) * max(0.0, second_bbox[3] - second_bbox[1])
        union_area = first_area + second_area - intersection_area
        if union_area <= 0.0:
            return 0.0
        return intersection_area / union_area
