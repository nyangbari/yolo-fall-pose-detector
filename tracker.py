from __future__ import annotations

from dataclasses import dataclass
import math

from config import AppConfig


@dataclass(slots=True)
class DetectionCandidate:
    detection_index: int
    bbox: tuple[float, float, float, float]
    score: float


@dataclass(slots=True)
class TrackAssignment:
    track_id: int
    detection_index: int
    confirmed: bool
    score: float


@dataclass(slots=True)
class Tracklet:
    track_id: int
    bbox: tuple[float, float, float, float]
    score: float
    last_seen: float
    hits: int = 1
    age: int = 1
    missed_frames: int = 0
    confirmed: bool = False


class ByteTrackStyleTracker:
    """A lightweight ByteTrack-inspired tracker using two-stage IoU matching.

    This intentionally does not copy ByteTrack's implementation. It follows the same
    high-level idea for our use case:
    1. Match confirmed tracks with high-confidence detections.
    2. Recover unmatched confirmed tracks with lower-confidence detections.
    3. Match tentative tracks with remaining high-confidence detections.
    4. Spawn new tracks only from strong detections.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._tracks: dict[int, Tracklet] = {}
        self._next_track_id = 1

    def update(self, detections: list[DetectionCandidate], current_time: float) -> list[TrackAssignment]:
        if not detections and not self._tracks:
            return []

        high_detections = [
            det for det in detections if det.score >= self._config.tracker_high_confidence_threshold
        ]
        low_detections = [
            det
            for det in detections
            if self._config.tracker_low_confidence_threshold <= det.score < self._config.tracker_high_confidence_threshold
        ]

        assignments: list[TrackAssignment] = []
        matched_track_ids: set[int] = set()

        confirmed_tracks = [track for track in self._tracks.values() if track.confirmed]
        tentative_tracks = [track for track in self._tracks.values() if not track.confirmed]

        matches, unmatched_confirmed_ids, unmatched_high = self._match(
            confirmed_tracks,
            high_detections,
            self._config.tracker_match_iou_threshold,
        )
        for track, detection in matches:
            self._update_track(track, detection, current_time)
            matched_track_ids.add(track.track_id)
            assignments.append(
                TrackAssignment(
                    track_id=track.track_id,
                    detection_index=detection.detection_index,
                    confirmed=track.confirmed,
                    score=detection.score,
                )
            )

        unmatched_confirmed_tracks = [
            self._tracks[track_id]
            for track_id in unmatched_confirmed_ids
            if track_id in self._tracks
        ]
        matches, unmatched_confirmed_ids, _ = self._match(
            unmatched_confirmed_tracks,
            low_detections,
            self._config.tracker_low_match_iou_threshold,
        )
        for track, detection in matches:
            self._update_track(track, detection, current_time)
            matched_track_ids.add(track.track_id)
            assignments.append(
                TrackAssignment(
                    track_id=track.track_id,
                    detection_index=detection.detection_index,
                    confirmed=track.confirmed,
                    score=detection.score,
                )
            )

        unmatched_confirmed_tracks = [
            self._tracks[track_id]
            for track_id in unmatched_confirmed_ids
            if track_id in self._tracks
        ]
        matches, unmatched_confirmed_ids, unmatched_high = self._match_by_proximity(
            unmatched_confirmed_tracks,
            unmatched_high,
            self._config.tracker_proximity_distance_ratio,
        )
        for track, detection in matches:
            self._update_track(track, detection, current_time)
            matched_track_ids.add(track.track_id)
            assignments.append(
                TrackAssignment(
                    track_id=track.track_id,
                    detection_index=detection.detection_index,
                    confirmed=track.confirmed,
                    score=detection.score,
                )
            )

        matches, unmatched_tentative_ids, unmatched_high = self._match(
            tentative_tracks,
            unmatched_high,
            self._config.tracker_unconfirmed_match_iou_threshold,
        )
        for track, detection in matches:
            self._update_track(track, detection, current_time)
            matched_track_ids.add(track.track_id)
            assignments.append(
                TrackAssignment(
                    track_id=track.track_id,
                    detection_index=detection.detection_index,
                    confirmed=track.confirmed,
                    score=detection.score,
                )
            )

        unmatched_tentative_tracks = [
            self._tracks[track_id]
            for track_id in unmatched_tentative_ids
            if track_id in self._tracks
        ]
        matches, _, unmatched_high = self._match_by_proximity(
            unmatched_tentative_tracks,
            unmatched_high,
            max(1.20, self._config.tracker_proximity_distance_ratio * 0.60),
        )
        for track, detection in matches:
            self._update_track(track, detection, current_time)
            matched_track_ids.add(track.track_id)
            assignments.append(
                TrackAssignment(
                    track_id=track.track_id,
                    detection_index=detection.detection_index,
                    confirmed=track.confirmed,
                    score=detection.score,
                )
            )

        for detection in unmatched_high:
            if detection.score < self._config.tracker_new_track_confidence_threshold:
                continue
            track = self._create_track(detection, current_time)
            matched_track_ids.add(track.track_id)
            assignments.append(
                TrackAssignment(
                    track_id=track.track_id,
                    detection_index=detection.detection_index,
                    confirmed=track.confirmed,
                    score=detection.score,
                )
            )

        self._mark_unmatched_tracks(matched_track_ids)
        self._prune_tracks()
        return assignments

    def active_track_ids(self) -> set[int]:
        return set(self._tracks.keys())

    def _create_track(self, detection: DetectionCandidate, current_time: float) -> Tracklet:
        track = Tracklet(
            track_id=self._next_track_id,
            bbox=detection.bbox,
            score=detection.score,
            last_seen=current_time,
            confirmed=self._config.tracker_min_confirmed_hits <= 1,
        )
        self._tracks[track.track_id] = track
        self._next_track_id += 1
        return track

    def _update_track(self, track: Tracklet, detection: DetectionCandidate, current_time: float) -> None:
        track.bbox = detection.bbox
        track.score = detection.score
        track.last_seen = current_time
        track.hits += 1
        track.age += 1
        track.missed_frames = 0
        if not track.confirmed and track.hits >= self._config.tracker_min_confirmed_hits:
            track.confirmed = True

    def _mark_unmatched_tracks(self, matched_track_ids: set[int]) -> None:
        for track in self._tracks.values():
            if track.track_id in matched_track_ids:
                continue
            track.age += 1
            track.missed_frames += 1

    def _prune_tracks(self) -> None:
        stale_ids = [
            track_id
            for track_id, track in self._tracks.items()
            if track.missed_frames > self._config.tracker_max_missed_frames
            or (not track.confirmed and track.missed_frames > 1)
        ]
        for track_id in stale_ids:
            del self._tracks[track_id]

    def _match(
        self,
        tracks: list[Tracklet],
        detections: list[DetectionCandidate],
        iou_threshold: float,
    ) -> tuple[list[tuple[Tracklet, DetectionCandidate]], list[int], list[DetectionCandidate]]:
        if not tracks or not detections:
            return [], [track.track_id for track in tracks], list(detections)

        candidate_pairs: list[tuple[float, int, int]] = []
        for track_index, track in enumerate(tracks):
            for detection_index, detection in enumerate(detections):
                iou = self._iou(track.bbox, detection.bbox)
                if iou < iou_threshold:
                    continue
                candidate_pairs.append((iou, track_index, detection_index))

        candidate_pairs.sort(reverse=True)

        matches: list[tuple[Tracklet, DetectionCandidate]] = []
        used_track_indices: set[int] = set()
        used_detection_indices: set[int] = set()

        for _, track_index, detection_index in candidate_pairs:
            if track_index in used_track_indices or detection_index in used_detection_indices:
                continue
            used_track_indices.add(track_index)
            used_detection_indices.add(detection_index)
            matches.append((tracks[track_index], detections[detection_index]))

        unmatched_track_ids = [
            tracks[index].track_id for index in range(len(tracks)) if index not in used_track_indices
        ]
        unmatched_detections = [
            detections[index] for index in range(len(detections)) if index not in used_detection_indices
        ]
        return matches, unmatched_track_ids, unmatched_detections

    def _match_by_proximity(
        self,
        tracks: list[Tracklet],
        detections: list[DetectionCandidate],
        distance_ratio_threshold: float,
    ) -> tuple[list[tuple[Tracklet, DetectionCandidate]], list[int], list[DetectionCandidate]]:
        if not tracks or not detections or distance_ratio_threshold <= 0:
            return [], [track.track_id for track in tracks], list(detections)

        candidate_pairs: list[tuple[float, int, int]] = []
        for track_index, track in enumerate(tracks):
            for detection_index, detection in enumerate(detections):
                normalized_distance = self._normalized_center_distance(track.bbox, detection.bbox)
                if normalized_distance > distance_ratio_threshold:
                    continue
                candidate_pairs.append((normalized_distance, track_index, detection_index))

        candidate_pairs.sort()

        matches: list[tuple[Tracklet, DetectionCandidate]] = []
        used_track_indices: set[int] = set()
        used_detection_indices: set[int] = set()

        for _, track_index, detection_index in candidate_pairs:
            if track_index in used_track_indices or detection_index in used_detection_indices:
                continue
            used_track_indices.add(track_index)
            used_detection_indices.add(detection_index)
            matches.append((tracks[track_index], detections[detection_index]))

        unmatched_track_ids = [
            tracks[index].track_id for index in range(len(tracks)) if index not in used_track_indices
        ]
        unmatched_detections = [
            detections[index] for index in range(len(detections)) if index not in used_detection_indices
        ]
        return matches, unmatched_track_ids, unmatched_detections

    def _iou(
        self,
        first_bbox: tuple[float, float, float, float],
        second_bbox: tuple[float, float, float, float],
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

    def _normalized_center_distance(
        self,
        first_bbox: tuple[float, float, float, float],
        second_bbox: tuple[float, float, float, float],
    ) -> float:
        first_center_x = (first_bbox[0] + first_bbox[2]) * 0.5
        first_center_y = (first_bbox[1] + first_bbox[3]) * 0.5
        second_center_x = (second_bbox[0] + second_bbox[2]) * 0.5
        second_center_y = (second_bbox[1] + second_bbox[3]) * 0.5

        center_distance = math.hypot(second_center_x - first_center_x, second_center_y - first_center_y)
        reference_scale = max(
            first_bbox[3] - first_bbox[1],
            second_bbox[3] - second_bbox[1],
            1.0,
        )
        return center_distance / reference_scale
