from __future__ import annotations

import time
from pathlib import Path

from config import AppConfig, parse_args
from detector import PoseFallDetector
from events import AlertGate, DetectionHistory
from ui import DashboardRenderer


class PoseFallDetectorApp:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._detector = PoseFallDetector(config)
        self._gate = AlertGate(config)
        self._history = DetectionHistory(config.history_limit)
        self._dashboard = DashboardRenderer(config.panel_width)
        self._video_writer = None
        self._video_output_path: Path | None = None

    def run(self) -> int:
        import cv2

        capture = self._open_source()
        source_fps = self._source_fps(capture)
        print("ℹ️ Pose Fall Guard is live. Press 'q' in the detector window to quit.")
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    if self._is_file_source():
                        print("ℹ️ Video ended.")
                    else:
                        print("⚠️ Camera frame read failed, stopping.")
                    break

                summary = self._detector.analyze(frame)
                triggered = self._gate.update(summary.target_visible)
                if triggered:
                    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                    self._history.record(timestamp, summary.strongest_score, summary.fallen_count)
                    print(
                        f"🚨🧍 {timestamp} | Fall suspect"
                        f" score={summary.strongest_score:.2f} count={summary.fallen_count}"
                    )

                composed = self._dashboard.compose(
                    summary.annotated_frame,
                    self._history.entries(),
                    summary.fallen_count,
                    summary.strongest_score,
                    summary.assessed_people,
                    self._gate.cooldown_ready(),
                    summary.status_text,
                    summary.debug_lines,
                )
                self._write_output_frame(composed, source_fps)
                cv2.imshow(self._config.window_name, composed)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            self._close_video_writer()
            capture.release()
            cv2.destroyAllWindows()
        return 0

    def _open_source(self):
        import cv2

        if self._config.camera_mode == "csi" and not self._opencv_supports_gstreamer(cv2):
            raise RuntimeError(
                "OpenCV was built without GStreamer support. Jetson CSI cameras need "
                "CAP_GSTREAMER + nvarguscamerasrc."
            )

        retries = self._config.camera_retries if self._is_live_source() else 1
        capture = None
        for attempt in range(1, retries + 1):
            candidate = self._open_capture_candidate(cv2)
            if candidate.isOpened():
                capture = candidate
                break
            print(f"⚠️ Source open failed ({attempt}/{retries}), retrying...")
            candidate.release()
            time.sleep(1)

        if capture is None or not capture.isOpened():
            if self._config.camera_mode == "csi":
                raise RuntimeError(
                    "Could not open the Jetson CSI camera. Check nvarguscamerasrc and sensor-id."
                )
            raise RuntimeError(f"Could not open source '{self._config.source}'.")

        try:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return capture

    def _open_capture_candidate(self, cv2):
        if self._config.camera_mode == "csi":
            pipeline = self._build_jetson_csi_pipeline()
            return cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

        source = self._resolved_source()
        capture = cv2.VideoCapture(source)
        if isinstance(source, int) and capture.isOpened():
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.camera_width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.camera_height)
            capture.set(cv2.CAP_PROP_FPS, self._config.camera_fps)
        return capture

    def _resolved_source(self) -> int | str:
        raw = self._config.source.strip()
        if raw.isdigit():
            return int(raw)
        return raw

    def _is_live_source(self) -> bool:
        if self._config.camera_mode == "csi":
            return True
        return isinstance(self._resolved_source(), int)

    def _is_file_source(self) -> bool:
        return self._config.camera_mode != "csi" and isinstance(self._resolved_source(), str)

    def _source_fps(self, capture) -> float:
        import cv2

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 1.0 or fps > 240.0:
            return 30.0
        return fps

    def _write_output_frame(self, frame, source_fps: float) -> None:
        import cv2

        if not self._is_file_source():
            return

        if self._video_writer is None:
            output_path = self._build_output_path()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            frame_height, frame_width = frame.shape[:2]
            writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                source_fps,
                (frame_width, frame_height),
            )
            if not writer.isOpened():
                print(f"⚠️ Could not open output writer for '{output_path}'.")
                return
            self._video_writer = writer
            self._video_output_path = output_path
            print(f"ℹ️ Saving UI output to {output_path}")

        self._video_writer.write(frame)

    def _close_video_writer(self) -> None:
        if self._video_writer is None:
            return
        self._video_writer.release()
        if self._video_output_path is not None:
            print(f"ℹ️ Saved UI output to {self._video_output_path}")
        self._video_writer = None
        self._video_output_path = None

    def _build_output_path(self) -> Path:
        source = str(self._resolved_source())
        source_path = Path(source)
        stem = source_path.stem or "source"
        safe_stem = "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in stem).strip("_")
        if not safe_stem:
            safe_stem = "source"
        return Path(__file__).resolve().parent / "outputs" / f"{safe_stem}_ui.mp4"

    def _build_jetson_csi_pipeline(self) -> str:
        return (
            "nvarguscamerasrc "
            f"sensor-id={self._config.camera_sensor_id} ! "
            f"video/x-raw(memory:NVMM), width={self._config.camera_width}, height={self._config.camera_height}, "
            f"format=NV12, framerate={self._config.camera_fps}/1 ! "
            f"nvvidconv flip-method={self._config.camera_flip_method} ! "
            "video/x-raw, format=BGRx ! "
            "videoconvert ! "
            "video/x-raw, format=BGR ! "
            "appsink drop=true max-buffers=1"
        )

    def _opencv_supports_gstreamer(self, cv2) -> bool:
        try:
            build_info = cv2.getBuildInformation()
        except Exception:
            return False
        return "GStreamer:                   YES" in build_info or "GStreamer: YES" in build_info


def main() -> int:
    return PoseFallDetectorApp(parse_args()).run()


if __name__ == "__main__":
    raise SystemExit(main())
