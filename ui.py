from __future__ import annotations

from events import AlertEvent


class DashboardRenderer:
    def __init__(self, panel_width: int) -> None:
        self._panel_width = panel_width

    def compose(
        self,
        frame,
        history: list[AlertEvent],
        fallen_count: int,
        strongest_score: float,
        assessed_people: int,
        cooldown_ready: bool,
        status_text: str,
        debug_lines: list[str],
    ):
        import cv2
        import numpy as np

        panel = np.full((frame.shape[0], self._panel_width, 3), (17, 22, 29), dtype=np.uint8)
        cv2.rectangle(panel, (0, 0), (self._panel_width - 1, frame.shape[0] - 1), (52, 60, 75), 1)
        cv2.rectangle(panel, (0, 0), (8, frame.shape[0] - 1), (0, 0, 255), -1 if fallen_count else 1)

        self._draw_header(panel, fallen_count, strongest_score, cooldown_ready, status_text)
        self._draw_metrics(panel, assessed_people, debug_lines)
        self._draw_history(panel, history)
        self._draw_footer(panel)
        return np.hstack([frame, panel])

    def _draw_header(
        self,
        panel,
        fallen_count: int,
        strongest_score: float,
        cooldown_ready: bool,
        status_text: str,
    ) -> None:
        import cv2

        card_top = 18
        card_bottom = 128
        cv2.rectangle(panel, (20, card_top), (self._panel_width - 18, card_bottom), (26, 33, 42), -1)
        cv2.rectangle(panel, (20, card_top), (self._panel_width - 18, card_bottom), (60, 70, 86), 1)

        count_color = (0, 0, 255) if fallen_count else (132, 142, 158)
        score_color = (0, 180, 255) if strongest_score >= 0.5 else (148, 159, 176)
        cv2.putText(panel, "POSE FALL GUARD", (30, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (190, 200, 212), 2)
        cv2.putText(panel, str(fallen_count), (30, 92), cv2.FONT_HERSHEY_DUPLEX, 1.6, count_color, 3)
        cv2.putText(panel, "suspects on screen", (94, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (236, 239, 244), 2)
        cv2.putText(panel, status_text, (94, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.52, score_color, 2)
        cv2.putText(
            panel,
            f"strongest score {strongest_score:.2f}",
            (30, 118),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (148, 159, 176),
            1,
        )

        self._draw_status_pill(
            panel,
            "ARMED" if cooldown_ready else "COOLDOWN",
            self._panel_width - 142,
            28,
            (72, 155, 96) if cooldown_ready else (0, 140, 220),
        )

    def _draw_metrics(self, panel, assessed_people: int, debug_lines: list[str]) -> None:
        import cv2

        cv2.putText(panel, "Live Metrics", (20, 164), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (218, 222, 228), 2)
        cv2.rectangle(panel, (20, 178), (self._panel_width - 18, 282), (24, 28, 35), -1)
        cv2.rectangle(panel, (20, 178), (self._panel_width - 18, 282), (49, 56, 67), 1)
        cv2.putText(
            panel,
            f"Assessed people: {assessed_people}",
            (32, 208),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (236, 239, 244),
            1,
        )

        y = 236
        for line in debug_lines[:3]:
            cv2.putText(panel, line, (32, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (145, 156, 171), 1)
            y += 24

    def _draw_history(self, panel, history: list[AlertEvent]) -> None:
        import cv2

        cv2.putText(panel, "Alert Timeline", (20, 322), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (218, 222, 228), 2)
        y = 350
        if not history:
            self._draw_empty_state(panel, y)
            return

        for event in reversed(history):
            card_top = y - 18
            card_bottom = y + 38
            if card_bottom > panel.shape[0] - 62:
                break

            cv2.rectangle(panel, (20, card_top), (self._panel_width - 18, card_bottom), (24, 28, 35), -1)
            cv2.rectangle(panel, (20, card_top), (self._panel_width - 18, card_bottom), (49, 56, 67), 1)
            cv2.putText(panel, event.timestamp, (34, y), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (148, 159, 176), 1)
            cv2.putText(
                panel,
                f"Fall suspect x{event.fallen_count} | score {event.score:.2f}",
                (34, y + 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.47,
                (0, 0, 255),
                2,
            )
            y += 66

    def _draw_empty_state(self, panel, y: int) -> None:
        import cv2

        card_top = y - 18
        card_bottom = y + 34
        cv2.rectangle(panel, (20, card_top), (self._panel_width - 18, card_bottom), (24, 28, 35), -1)
        cv2.rectangle(panel, (20, card_top), (self._panel_width - 18, card_bottom), (49, 56, 67), 1)
        cv2.circle(panel, (38, y + 18), 8, (72, 155, 96), -1)
        cv2.putText(panel, "Watching for bbox drops and pose collapse", (56, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (164, 173, 186), 1)

    def _draw_footer(self, panel) -> None:
        import cv2

        footer_y = panel.shape[0] - 38
        cv2.line(panel, (20, footer_y - 16), (self._panel_width - 20, footer_y - 16), (49, 56, 67), 1)
        cv2.putText(panel, "Model: detect + track + selective pose", (20, footer_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (158, 168, 181), 1)
        cv2.putText(panel, "Press Q to quit", (self._panel_width - 132, footer_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (158, 168, 181), 1)

    def _draw_status_pill(self, panel, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
        import cv2

        width = 112
        height = 28
        cv2.rectangle(panel, (x, y), (x + width, y + height), color, -1)
        cv2.putText(panel, text, (x + 12, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)
