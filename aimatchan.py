"""
AImatchan GUI: load a video + detection sidecar, scrub through it,
click on detections to assign them as Fighter A (red) or Fighter B (blue).
Assignments propagate forward by IoU matching until they fail; failed
frames are flagged on the timeline so you can jump to them and fix.

Output: an .edit.pkl next to the sidecar containing per-frame {A, B}
detection indices.

Usage:
    python aimatchan.py VIDEO SIDECAR
"""
from __future__ import annotations

import argparse
import copy
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import (Qt, QPoint, QRect, QSize, QTimer, QProcess,
                          pyqtSignal)
from PyQt6.QtGui import (QImage, QPainter, QPen, QColor, QBrush, QFont,
                         QMouseEvent, QKeyEvent, QPaintEvent, QWheelEvent,
                         QCursor, QPixmap)
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel,
                             QPushButton, QVBoxLayout, QHBoxLayout, QSlider,
                             QFileDialog, QStatusBar, QSizePolicy,
                             QMessageBox, QCheckBox, QDialog,
                             QDialogButtonBox, QFormLayout, QSpinBox,
                             QDoubleSpinBox, QComboBox, QLineEdit,
                             QPlainTextEdit)

from core import (iou, crop_for_pair, detect_bows, IOU_PROPAGATE_MIN,
                  SHINAI_PAD_FACTOR, HEADSPACE_FACTOR,
                  MARGIN_X, MARGIN_Y_TOP, MARGIN_Y_BOTTOM)

import json


_DIR = Path(__file__).resolve().parent
_DATA_DIR = _DIR / "data"
CONFIG_FILE = _DATA_DIR / "aimatchan_config.json"
# Pre-2026 location; imported once if the new config file doesn't exist yet.
_LEGACY_FILE = Path.home() / ".config" / "autotrack" / "settings.json"

DEFAULTS = {
    # Timeline wheel: True flips the wheel direction.
    # Pan default: wheel up = forward in time (right).
    # Zoom default: ctrl+wheel up = zoom in.
    "wheel_pan_inverted": False,
    "wheel_zoom_inverted": False,
    # Render dialog — remembered between runs.
    "render_preset": 1,             # index into RenderDialog.PRESETS (1440p)
    "render_width": 2560,
    "render_height": 1440,
    "render_smooth": 30,
    "render_limit_preset": 0,       # index into RenderDialog.LIMIT_PRESETS
    "render_limit_sec": 240,
    "render_overlay": False,
    "render_out_dir": "",
}


def load_config() -> dict:
    """Read the config file, filling anything missing from DEFAULTS.
    Keys not in DEFAULTS are kept as-is, so a value written by another
    build survives a round-trip instead of being silently dropped."""
    path = CONFIG_FILE if CONFIG_FILE.exists() else _LEGACY_FILE
    if path.exists():
        try:
            with path.open() as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                return {**DEFAULTS, **saved}
        except Exception:
            pass
    return dict(DEFAULTS)


def save_config(data: dict) -> None:
    """Write the whole config dict. Never raises — a settings file we
    can't write must not take the editor down mid-session."""
    try:
        _DATA_DIR.mkdir(parents=True, exist_ok=True)
        with CONFIG_FILE.open("w") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"Failed to save config: {e}")


class Settings:
    """Singleton view over load_config()/save_config().
    Accessed via Settings.get_instance()."""

    DEFAULTS = DEFAULTS

    _instance = None

    def __init__(self) -> None:
        self._data: dict = load_config()

    @classmethod
    def get_instance(cls) -> "Settings":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def load(self) -> None:
        self._data = load_config()

    def save(self) -> None:
        save_config(self._data)

    def get(self, key: str, default=None):
        return self._data.get(key, DEFAULTS.get(key, default))

    def set(self, key: str, value) -> None:
        self._data[key] = value
        self.save()

    def update(self, values: dict) -> None:
        """Set several keys with a single write."""
        self._data.update(values)
        self.save()


def _make_crosshair_cursor(color: QColor, size: int = 28) -> QCursor:
    """Build a colored crosshair QCursor (transparent background)."""
    pix = QPixmap(size, size)
    pix.fill(QColor(0, 0, 0, 0))
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    # Outer dark stroke for contrast on light backgrounds.
    p.setPen(QPen(QColor(0, 0, 0, 200), 3))
    c = size // 2
    p.drawLine(c, 1, c, size - 2)
    p.drawLine(1, c, size - 2, c)
    # Inner colored stroke.
    p.setPen(QPen(color, 1))
    p.drawLine(c, 1, c, size - 2)
    p.drawLine(1, c, size - 2, c)
    # Center gap so the click point is visible.
    p.setPen(QPen(QColor(0, 0, 0, 0), 1))
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
    p.fillRect(c - 2, c - 2, 5, 5, QColor(0, 0, 0, 0))
    p.end()
    return QCursor(pix, c, c)


def _make_x_cursor(size: int = 28) -> QCursor:
    """Build a white X cursor with dark outline — used for clear mode."""
    pix = QPixmap(size, size)
    pix.fill(QColor(0, 0, 0, 0))
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    c = size // 2
    pad = 5
    # Outer dark stroke.
    p.setPen(QPen(QColor(0, 0, 0, 220), 4))
    p.drawLine(pad, pad, size - pad - 1, size - pad - 1)
    p.drawLine(size - pad - 1, pad, pad, size - pad - 1)
    # Inner white stroke.
    p.setPen(QPen(QColor(245, 245, 245), 2))
    p.drawLine(pad, pad, size - pad - 1, size - pad - 1)
    p.drawLine(size - pad - 1, pad, pad, size - pad - 1)
    p.end()
    return QCursor(pix, c, c)


class Timeline(QWidget):
    """Custom timeline with bow markers and match-segment bars.
    Emits seek(int) when clicked, and viewport_changed(start, end) when
    the visible frame range changes (zoom/pan)."""

    seek = pyqtSignal(int)
    viewport_changed = pyqtSignal(int, int)
    bow_remove = pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(64)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Fixed)
        self._n = 1
        self._cur = 0
        self._bows: list[int] = []
        self._segments: list[tuple[int, int]] = []
        self._pending_start: int | None = None
        self._states: list[int] = []   # 0=none, 1=partial, 3=both
        # Zoomable viewport: [view_start, view_end] inclusive frame indices.
        self._view_start = 0
        self._view_end = 0
        # Time base for the scale strip. Source-video absolute seconds for
        # frame i = (start_frame + i) / fps.
        self._fps = 30.0
        self._start_frame = 0
        # Wheel-direction settings (settable via Settings dialog).
        self._wheel_pan_inverted = False
        self._wheel_zoom_inverted = False
        self.setMouseTracking(True)

    def set_time_base(self, fps: float, start_frame: int) -> None:
        self._fps = max(1e-6, float(fps))
        self._start_frame = int(start_frame)
        self.update()

    def set_wheel_options(self, pan_inverted: bool, zoom_inverted: bool) -> None:
        self._wheel_pan_inverted = bool(pan_inverted)
        self._wheel_zoom_inverted = bool(zoom_inverted)

    def configure(self, n: int, bows: list[int],
                  segments: list[tuple[int, int]]) -> None:
        self._n = max(1, n)
        self._bows = bows
        self._segments = segments
        # Initialise or fix viewport.
        if self._view_end <= self._view_start:
            self._view_start = 0
            self._view_end = self._n - 1
        else:
            self._view_end = min(self._view_end, self._n - 1)
            self._view_start = min(self._view_start, self._view_end)
        self.update()

    def set_position(self, cur: int) -> None:
        self._cur = cur
        self.update()

    def set_pending_start(self, frame: int | None) -> None:
        self._pending_start = frame
        self.update()

    def set_assignments(self, assignments: list[dict]) -> None:
        # 0=none, 1=B missing (only A visible), 2=A missing (only B visible),
        # 3=both. Collisions (A==B) collapse to state 1 since A wins the paint
        # loop, so visually only the red box shows up — same as "A only".
        out = []
        for asg in assignments:
            a = asg.get("A"); b = asg.get("B")
            if a is None and b is None:
                out.append(0)
            elif b is None or a == b:
                out.append(1)
            elif a is None:
                out.append(2)
            else:
                out.append(3)
        self._states = out
        self.update()

    def _x(self, frame: int) -> int:
        span = max(1, self._view_end - self._view_start)
        return int((frame - self._view_start) / span * (self.width() - 1))

    def _frame_at(self, x: int) -> int:
        x = max(0, min(self.width() - 1, x))
        span = max(1, self._view_end - self._view_start)
        return self._view_start + int(round(x / max(1, self.width() - 1) * span))

    @staticmethod
    def _pick_tick_step(secs_visible: float, target_ticks: int) -> float:
        target_ticks = max(2, target_ticks)
        rough = secs_visible / target_ticks
        for step in (0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600,
                     1200, 1800, 3600):
            if step >= rough:
                return float(step)
        return 3600.0

    @staticmethod
    def _format_time(secs: float, step: float) -> str:
        # Sub-second steps: show one decimal.
        if step < 1.0:
            return f"{secs:.1f}s"
        total = int(round(secs))
        if total < 60:
            return f"0:{total:02d}"
        m, s = divmod(total, 60)
        if m < 60:
            return f"{m}:{s:02d}"
        hh, mm = divmod(m, 60)
        return f"{hh}:{mm:02d}:{s:02d}"

    def paintEvent(self, _: QPaintEvent) -> None:
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(40, 40, 40))

        # Time scale strip at the top.
        scale_h = 18
        view_frames = max(1, self._view_end - self._view_start)
        secs_visible = view_frames / self._fps
        target_ticks = max(3, w // 90)
        step_s = self._pick_tick_step(secs_visible, target_ticks)
        view_start_s = (self._start_frame + self._view_start) / self._fps
        view_end_s = (self._start_frame + self._view_end) / self._fps
        first_tick = step_s * (int(view_start_s / step_s)
                               + (0 if view_start_s % step_s < 1e-6 else 1))
        font = QFont(); font.setPointSize(9); p.setFont(font)
        fm = p.fontMetrics()
        tick_pen = QPen(QColor(220, 220, 220), 1)
        text_color = QColor(245, 245, 245)
        t = first_tick
        last_label_right = -1_000_000
        while t <= view_end_s + 1e-6:
            frame_rel = t * self._fps - self._start_frame
            x = self._x(int(round(frame_rel)))
            p.setPen(tick_pen)
            p.drawLine(x, scale_h - 6, x, scale_h - 1)
            lbl = self._format_time(t, step_s)
            tw = fm.horizontalAdvance(lbl)
            lx = max(0, min(w - tw, x - tw // 2))
            # Skip labels that would overlap the previous one.
            if lx > last_label_right + 4:
                p.setPen(text_color)
                p.drawText(lx, scale_h - 8, lbl)
                last_label_right = lx + tw
            t += step_s

        body_top = scale_h
        body_h = h - scale_h
        track_y = body_top + body_h // 2 - 4
        seg_top = track_y - 6
        seg_bot = track_y + 6
        strip_top = seg_bot + 3
        strip_h = 7

        # Assignment status strip. Color = the slot that's MISSING (so the
        # strip tells you what still needs fixing, and matches the auto-jump
        # cursor color).
        if self._states:
            colors = {
                0: QColor(90, 90, 90),
                1: QColor(50, 120, 255),    # only A visible → B missing → blue
                2: QColor(255, 50, 50),     # only B visible → A missing → red
                3: QColor(40, 180, 90),
            }
            p.setPen(Qt.PenStyle.NoPen)
            lo = max(0, self._view_start)
            hi = min(len(self._states) - 1, self._view_end)
            run_start = lo
            run_state = self._states[lo]
            for i in range(lo + 1, hi + 1):
                if self._states[i] != run_state:
                    x0 = self._x(run_start); x1 = self._x(i)
                    p.setBrush(QBrush(colors[run_state]))
                    p.drawRect(x0, strip_top, max(1, x1 - x0), strip_h)
                    run_start = i
                    run_state = self._states[i]
            x0 = self._x(run_start); x1 = self._x(hi) + 1
            p.setBrush(QBrush(colors[run_state]))
            p.drawRect(x0, strip_top, max(1, x1 - x0), strip_h)

        # Track line.
        p.setPen(QPen(QColor(80, 80, 80), 1))
        p.drawLine(0, track_y, w, track_y)

        # Segments: green outlined bars (so they're distinguishable from
        # the green status strip).
        p.setPen(QPen(QColor(80, 230, 130), 2))
        p.setBrush(QBrush(QColor(40, 180, 90, 90)))
        for s, e in self._segments:
            x1 = self._x(s); x2 = self._x(e)
            p.drawRect(x1, seg_top, max(2, x2 - x1), seg_bot - seg_top)
        # Pending start (open segment).
        if self._pending_start is not None:
            x = self._x(self._pending_start)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(QColor(255, 200, 0, 220)))
            p.drawRect(x, seg_top, 3, seg_bot - seg_top)

        # Bow markers: vertical orange ticks (clipped to body so they don't
        # bleed through the time-scale text).
        p.setPen(QPen(QColor(255, 140, 30), 2))
        for f in self._bows:
            x = self._x(f)
            p.drawLine(x, body_top, x, h - 2)

        # Cursor: white needle (full height including scale strip).
        p.setPen(QPen(QColor(240, 240, 240), 2))
        x = self._x(self._cur)
        p.drawLine(x, 0, x, h)

    def mousePressEvent(self, e: QMouseEvent) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            self.seek.emit(self._frame_at(int(e.position().x())))
        elif e.button() == Qt.MouseButton.RightButton:
            # Right-click within ~6 px of a bow tick removes it.
            x = int(e.position().x())
            best = None; best_dist = 7
            for f in self._bows:
                if not (self._view_start <= f <= self._view_end):
                    continue
                d = abs(self._x(f) - x)
                if d < best_dist:
                    best_dist = d; best = f
            if best is not None:
                self.bow_remove.emit(best)

    def mouseDoubleClickEvent(self, e: QMouseEvent) -> None:
        # Reset zoom to full view.
        self._view_start = 0
        self._view_end = max(0, self._n - 1)
        self.viewport_changed.emit(self._view_start, self._view_end)
        self.update()

    def wheelEvent(self, e: QWheelEvent) -> None:
        delta = e.angleDelta().y()
        if delta == 0:
            return
        # Honor user-configured wheel direction inversion.
        if self._wheel_zoom_inverted and (
                e.modifiers() & Qt.KeyboardModifier.ControlModifier):
            zoom_delta = -delta
        else:
            zoom_delta = delta
        pan_delta = -delta if self._wheel_pan_inverted else delta
        ctrl = bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if ctrl:
            # Zoom around mouse position.
            factor = 1.25 if zoom_delta > 0 else 1.0 / 1.25
            cur_span = max(1, self._view_end - self._view_start)
            new_span = max(20, min(self._n - 1, int(round(cur_span / factor))))
            mouse_frame = self._frame_at(int(e.position().x()))
            mouse_frac = (e.position().x() / max(1, self.width() - 1))
            new_start = int(round(mouse_frame - mouse_frac * new_span))
            new_end = new_start + new_span
            if new_start < 0:
                new_start = 0; new_end = new_span
            if new_end > self._n - 1:
                new_end = self._n - 1; new_start = max(0, new_end - new_span)
            self._view_start = new_start
            self._view_end = new_end
            self.viewport_changed.emit(self._view_start, self._view_end)
            self.update()
            e.accept()
        else:
            # Pan when zoomed (no-op when full view). Direction depends on
            # the user's settings (default: wheel up → forward in time).
            cur_span = self._view_end - self._view_start
            if cur_span >= self._n - 1:
                return
            shift = int(pan_delta / 120 * cur_span * 0.15)
            if shift == 0:
                shift = 1 if pan_delta > 0 else -1
            new_start = self._view_start + shift
            new_end = self._view_end + shift
            if new_start < 0:
                new_start = 0; new_end = cur_span
            if new_end > self._n - 1:
                new_end = self._n - 1; new_start = new_end - cur_span
            self._view_start = new_start
            self._view_end = new_end
            self.viewport_changed.emit(self._view_start, self._view_end)
            self.update()
            e.accept()


class HeadspaceCurve(QWidget):
    """Editable per-frame headspace curve. Left-click empty area to add
    a control point at that (frame, value); left-click+drag a point to
    move it vertically; right-click a point to remove it. Values between
    points are linearly interpolated; before/after the first/last point
    they plateau."""

    curve_changed = pyqtSignal()

    Y_MIN = 0.0
    Y_MAX = 1.0
    HIT_RADIUS = 8
    DEFAULT = 0.10

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(72)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self._n = 1
        self._cur = 0
        self._view_start = 0
        self._view_end = 0
        self._points: list[list[float]] = []   # [[frame, value], ...]
        self._dragging: int | None = None

    # ---- configuration ----

    def configure(self, n: int) -> None:
        self._n = max(1, n)
        if self._view_end <= self._view_start:
            self._view_start = 0
            self._view_end = self._n - 1
        else:
            self._view_end = min(self._view_end, self._n - 1)
            self._view_start = min(self._view_start, self._view_end)
        self.update()

    def set_viewport(self, start: int, end: int) -> None:
        self._view_start = max(0, int(start))
        self._view_end = max(self._view_start, min(self._n - 1, int(end)))
        self.update()

    def set_position(self, cur: int) -> None:
        self._cur = cur
        self.update()

    def set_points(self, pts: list[tuple[int, float]]) -> None:
        self._points = sorted(
            ([int(f), float(v)] for f, v in pts),
            key=lambda p: p[0],
        )
        self.update()

    def points(self) -> list[tuple[int, float]]:
        return [(int(p[0]), float(p[1])) for p in self._points]

    # ---- evaluation ----

    def value_at(self, frame: int) -> float:
        if not self._points:
            return self.DEFAULT
        if frame <= self._points[0][0]:
            return self._points[0][1]
        if frame >= self._points[-1][0]:
            return self._points[-1][1]
        for i in range(len(self._points) - 1):
            x0, y0 = self._points[i]
            x1, y1 = self._points[i + 1]
            if x0 <= frame <= x1:
                if x1 == x0:
                    return y0
                t = (frame - x0) / (x1 - x0)
                return y0 + (y1 - y0) * t
        return self._points[-1][1]

    # ---- pixel mapping ----

    def _x(self, frame: float) -> int:
        span = max(1, self._view_end - self._view_start)
        return int((frame - self._view_start) / span * (self.width() - 1))

    def _y(self, value: float) -> int:
        rng = max(1e-6, self.Y_MAX - self.Y_MIN)
        h = self.height()
        return int((1.0 - (value - self.Y_MIN) / rng) * (h - 1))

    def _frame_at(self, x: int) -> int:
        x = max(0, min(self.width() - 1, x))
        span = max(1, self._view_end - self._view_start)
        return self._view_start + int(round(
            x / max(1, self.width() - 1) * span))

    def _value_at(self, y: int) -> float:
        h = self.height()
        y = max(0, min(h - 1, y))
        rng = self.Y_MAX - self.Y_MIN
        return self.Y_MAX - (y / max(1, h - 1)) * rng

    def _hit_point(self, x: int, y: int) -> int | None:
        for i, (fx, fy) in enumerate(self._points):
            if not (self._view_start - 1 <= fx <= self._view_end + 1):
                continue
            px, py = self._x(fx), self._y(fy)
            if (px - x) ** 2 + (py - y) ** 2 <= self.HIT_RADIUS ** 2:
                return i
        return None

    # ---- painting ----

    def paintEvent(self, _: QPaintEvent) -> None:
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(28, 28, 28))

        # Horizontal value gridlines + tiny labels.
        font = QFont(); font.setPointSize(7); p.setFont(font)
        for v, lbl in ((0.25, "0.25"), (0.5, "0.5"), (0.75, "0.75")):
            yy = self._y(v)
            p.setPen(QPen(QColor(55, 55, 55), 1))
            p.drawLine(0, yy, w, yy)
            p.setPen(QPen(QColor(120, 120, 120)))
            p.drawText(2, yy - 1, lbl)

        # Curve.
        if self._points:
            poly_xy: list[tuple[int, int]] = [
                (0, self._y(self.value_at(self._view_start)))
            ]
            for fx, fy in self._points:
                if self._view_start <= fx <= self._view_end:
                    poly_xy.append((self._x(fx), self._y(fy)))
            poly_xy.append((w - 1, self._y(self.value_at(self._view_end))))
            p.setPen(QPen(QColor(120, 220, 255), 2))
            for i in range(len(poly_xy) - 1):
                x0, y0 = poly_xy[i]; x1, y1 = poly_xy[i + 1]
                p.drawLine(x0, y0, x1, y1)
            # Control point handles.
            for i, (fx, fy) in enumerate(self._points):
                if not (self._view_start <= fx <= self._view_end):
                    continue
                px, py = self._x(fx), self._y(fy)
                p.setPen(QPen(QColor(0, 0, 0), 1))
                fill = QColor(255, 220, 80) if i != self._dragging \
                    else QColor(255, 255, 255)
                p.setBrush(QBrush(fill))
                p.drawEllipse(px - 5, py - 5, 10, 10)
        else:
            yy = self._y(self.DEFAULT)
            p.setPen(QPen(QColor(120, 120, 120), 1, Qt.PenStyle.DashLine))
            p.drawLine(0, yy, w, yy)

        # Cursor needle.
        p.setPen(QPen(QColor(240, 240, 240), 1))
        cx = self._x(self._cur)
        p.drawLine(cx, 0, cx, h)

    # ---- mouse ----

    def mousePressEvent(self, e: QMouseEvent) -> None:
        x, y = int(e.position().x()), int(e.position().y())
        if e.button() == Qt.MouseButton.LeftButton:
            hit = self._hit_point(x, y)
            if hit is not None:
                self._dragging = hit
                self.update()
                return
            frame = self._frame_at(x)
            value = max(self.Y_MIN, min(self.Y_MAX, self._value_at(y)))
            existing = next((i for i, q in enumerate(self._points)
                             if q[0] == frame), None)
            if existing is not None:
                self._points[existing][1] = value
                self._dragging = existing
            else:
                self._points.append([frame, value])
                self._points.sort(key=lambda p: p[0])
                self._dragging = next(i for i, q in enumerate(self._points)
                                      if q[0] == frame)
            self.curve_changed.emit()
            self.update()
        elif e.button() == Qt.MouseButton.RightButton:
            hit = self._hit_point(x, y)
            if hit is not None:
                del self._points[hit]
                self._dragging = None
                self.curve_changed.emit()
                self.update()

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        if self._dragging is None:
            return
        y = int(e.position().y())
        value = max(self.Y_MIN, min(self.Y_MAX, self._value_at(y)))
        self._points[self._dragging][1] = value
        self.curve_changed.emit()
        self.update()

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        if self._dragging is not None:
            self._dragging = None
            self.update()


class VideoCanvas(QWidget):
    """Displays one frame of video with detection overlays.
    Reports clicks back in original-video coordinates."""

    clicked = pyqtSignal(QPoint)  # in original video coords
    box_drawn = pyqtSignal(int, int, int, int)  # x1, y1, x2, y2 (source coords)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(800, 450)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self._frame: np.ndarray | None = None      # BGR original
        self._frame_w = 0
        self._frame_h = 0
        # Click-vs-drag tracking (left button only, in assign-able modes).
        self._draw_start: tuple[float, float] | None = None
        self._draw_end: tuple[float, float] | None = None
        self._boxes: np.ndarray = np.zeros((0, 4), dtype=np.float32)
        self._kpts: np.ndarray = np.zeros((0, 17, 3), dtype=np.float32)
        self._assign_a: int | None = None
        self._assign_b: int | None = None
        # Phantom (interpolated) boxes for occluded/unassigned slots.
        self._phantom_a: np.ndarray | None = None
        self._phantom_b: np.ndarray | None = None
        # Shinai (bat-class) detections, drawn as yellow overlays.
        self._shinai_boxes: np.ndarray | None = None
        self._shinai_confs: np.ndarray | None = None
        # White-marking blobs (kissaki tip + nakayui), drawn as small dots.
        self._markings: list[tuple[float, float, float]] = []
        self._crop_rect: tuple[int, int, int, int] | None = None  # x,y,w,h
        # Zoom/pan state. _zoom=1 → full frame fits widget.
        # (_center_x, _center_y) is the original-frame point at the centre
        # of the displayed sub-rect.
        self._zoom = 1.0
        self._center_x = 0.0
        self._center_y = 0.0
        # Last-paint geometry, for click mapping (origin of displayed
        # sub-rect in original coords + display scale + letterbox offset).
        self._origin_x = 0.0
        self._origin_y = 0.0
        self._disp_x = 0
        self._disp_y = 0
        self._disp_scale = 1.0
        # Pan state.
        self._panning = False
        self._pan_button: Qt.MouseButton = Qt.MouseButton.NoButton
        self._pan_start_widget: tuple[float, float] = (0.0, 0.0)
        self._pan_start_center: tuple[float, float] = (0.0, 0.0)
        self._saved_cursor: QCursor | None = None

    def set_frame(self, frame: np.ndarray) -> None:
        self._frame = frame
        first = self._frame_w == 0
        self._frame_h, self._frame_w = frame.shape[:2]
        if first:
            self._center_x = self._frame_w / 2
            self._center_y = self._frame_h / 2
        self.update()

    def reset_zoom(self) -> None:
        self._zoom = 1.0
        self._center_x = self._frame_w / 2
        self._center_y = self._frame_h / 2
        self.update()

    def set_detections(self, boxes: np.ndarray, kpts: np.ndarray) -> None:
        self._boxes = boxes
        self._kpts = kpts
        self.update()

    def set_assignments(self, a: int | None, b: int | None) -> None:
        self._assign_a = a
        self._assign_b = b
        self.update()

    def set_phantoms(self, phantom_a: np.ndarray | None,
                     phantom_b: np.ndarray | None) -> None:
        self._phantom_a = phantom_a
        self._phantom_b = phantom_b
        self.update()

    def set_shinai(self, boxes: np.ndarray | None,
                   confs: np.ndarray | None) -> None:
        self._shinai_boxes = boxes
        self._shinai_confs = confs
        self.update()

    def set_markings(self, markings: list | None) -> None:
        self._markings = list(markings) if markings else []
        self.update()

    def set_crop(self, rect: tuple[int, int, int, int] | None) -> None:
        self._crop_rect = rect
        self.update()

    def paintEvent(self, _: QPaintEvent) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(20, 20, 20))
        if self._frame is None:
            font = QFont(); font.setPointSize(20); p.setFont(font)
            p.setPen(QPen(QColor(140, 140, 140)))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "Open a video to begin\n\nFile → Open Video… (Ctrl+O)")
            return

        ww, wh = self.width(), self.height()

        # Determine sub-rect of original frame to display, preserving aspect.
        sub_w = self._frame_w / self._zoom
        sub_h = self._frame_h / self._zoom
        ox = self._center_x - sub_w / 2
        oy = self._center_y - sub_h / 2
        # Clamp pan so sub stays inside frame.
        if ox < 0: ox = 0
        if oy < 0: oy = 0
        if ox + sub_w > self._frame_w: ox = self._frame_w - sub_w
        if oy + sub_h > self._frame_h: oy = self._frame_h - sub_h
        # Sync centre after clamp so future zooms behave.
        self._center_x = ox + sub_w / 2
        self._center_y = oy + sub_h / 2
        self._origin_x = ox
        self._origin_y = oy

        # Letterbox-fit sub-rect into widget. Aspect preserved → simple.
        scale = min(ww / sub_w, wh / sub_h)
        dw = int(sub_w * scale)
        dh = int(sub_h * scale)
        dx = (ww - dw) // 2
        dy = (wh - dh) // 2
        self._disp_x, self._disp_y, self._disp_scale = dx, dy, scale

        # Crop sub-rect from frame and draw.
        ix1 = max(0, int(ox))
        iy1 = max(0, int(oy))
        ix2 = min(self._frame_w, int(ox + sub_w))
        iy2 = min(self._frame_h, int(oy + sub_h))
        sub = self._frame[iy1:iy2, ix1:ix2]
        rgb = cv2.cvtColor(sub, cv2.COLOR_BGR2RGB)
        small = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_AREA)
        qimg = QImage(small.data, dw, dh, dw * 3,
                      QImage.Format.Format_RGB888)
        p.drawImage(dx, dy, qimg)

        def to_w(ox_orig: float, oy_orig: float) -> tuple[int, int]:
            return (int((ox_orig - self._origin_x) * scale + dx),
                    int((oy_orig - self._origin_y) * scale + dy))

        # Draw detections.
        font = QFont(); font.setPointSize(10); p.setFont(font)
        for i, box in enumerate(self._boxes):
            x1, y1 = to_w(box[0], box[1])
            x2, y2 = to_w(box[2], box[3])
            if i == self._assign_a:
                col = QColor(255, 50, 50); width = 4; tag = "A"
            elif i == self._assign_b:
                col = QColor(50, 120, 255); width = 4; tag = "B"
            else:
                col = QColor(180, 180, 180); width = 1; tag = str(i)
            p.setPen(QPen(col, width))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(x1, y1, x2 - x1, y2 - y1)
            p.setBrush(QBrush(QColor(0, 0, 0, 160)))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRect(x1, y1 - 18, 24, 18)
            p.setPen(QPen(col))
            p.drawText(x1 + 3, y1 - 4, tag)

        # Draw phantom (interpolated) boxes — dashed, semi-transparent.
        for phantom, col, tag in (
                (self._phantom_a, QColor(255, 50, 50, 200), "A?"),
                (self._phantom_b, QColor(50, 120, 255, 200), "B?")):
            if phantom is None:
                continue
            px1, py1 = to_w(float(phantom[0]), float(phantom[1]))
            px2, py2 = to_w(float(phantom[2]), float(phantom[3]))
            pen = QPen(col, 2, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(px1, py1, px2 - px1, py2 - py1)
            p.setBrush(QBrush(QColor(0, 0, 0, 160)))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRect(px1, py1 - 18, 28, 18)
            p.setPen(QPen(col))
            p.drawText(px1 + 3, py1 - 4, tag)

        # Draw shinai (bat-class) detections in yellow.
        if self._shinai_boxes is not None and len(self._shinai_boxes) > 0:
            font_s = QFont(); font_s.setPointSize(9); p.setFont(font_s)
            for i, sb in enumerate(self._shinai_boxes):
                sx1, sy1 = to_w(float(sb[0]), float(sb[1]))
                sx2, sy2 = to_w(float(sb[2]), float(sb[3]))
                p.setPen(QPen(QColor(255, 220, 0), 2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(sx1, sy1, sx2 - sx1, sy2 - sy1)
                conf = (float(self._shinai_confs[i])
                        if self._shinai_confs is not None
                        and i < len(self._shinai_confs) else 0.0)
                lbl = f"shinai? {conf:.2f}"
                p.setBrush(QBrush(QColor(0, 0, 0, 180)))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawRect(sx1, sy2, 110, 16)
                p.setPen(QPen(QColor(255, 220, 0)))
                p.drawText(sx1 + 4, sy2 + 12, lbl)

        # Draw shinai-marking blobs as small yellow dots.
        if self._markings:
            for mx, my, area in self._markings:
                wx, wy = to_w(float(mx), float(my))
                # Use sqrt of area as a rough radius in source pixels, then
                # scale by display_scale to widget pixels.
                r_src = max(2.0, (float(area) / 3.14159) ** 0.5)
                r = max(3, int(round(r_src * self._disp_scale)))
                p.setBrush(QBrush(QColor(255, 240, 60, 220)))
                p.setPen(QPen(QColor(0, 0, 0), 1))
                p.drawEllipse(wx - r, wy - r, r * 2, r * 2)

        # Draw crop rectangle.
        if self._crop_rect is not None:
            cx, cy, cw, ch = self._crop_rect
            rx, ry = to_w(cx, cy)
            rx2, ry2 = to_w(cx + cw, cy + ch)
            p.setPen(QPen(QColor(0, 255, 200), 2, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(rx, ry, rx2 - rx, ry2 - ry)

        # Rubber-band drag rectangle (in-progress manual phantom).
        if self._draw_start is not None and self._draw_end is not None:
            sx, sy = self._draw_start
            ex, ey = self._draw_end
            wsx, wsy = to_w(sx, sy)
            wex, wey = to_w(ex, ey)
            x1, x2 = sorted((wsx, wex))
            y1, y2 = sorted((wsy, wey))
            if abs(x2 - x1) > 1 or abs(y2 - y1) > 1:
                p.setPen(QPen(QColor(255, 220, 0), 2, Qt.PenStyle.DashLine))
                p.setBrush(QBrush(QColor(255, 220, 0, 40)))
                p.drawRect(x1, y1, x2 - x1, y2 - y1)

    def mousePressEvent(self, e: QMouseEvent) -> None:
        if self._frame is None or self._disp_scale == 0:
            return
        ctrl = bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier)
        # Pan: middle, right, or ctrl+left.
        if e.button() in (Qt.MouseButton.MiddleButton,
                          Qt.MouseButton.RightButton) or (
                e.button() == Qt.MouseButton.LeftButton and ctrl):
            if self._zoom > 1.0:
                self._panning = True
                self._pan_button = e.button()
                self._pan_start_widget = (e.position().x(), e.position().y())
                self._pan_start_center = (self._center_x, self._center_y)
                self._saved_cursor = self.cursor()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            e.accept()
            return
        if e.button() != Qt.MouseButton.LeftButton:
            return
        x = self._origin_x + (e.position().x() - self._disp_x) / self._disp_scale
        y = self._origin_y + (e.position().y() - self._disp_y) / self._disp_scale
        if 0 <= x < self._frame_w and 0 <= y < self._frame_h:
            # Start tracking — could resolve as click (no drag) or
            # drag-to-draw (rubber-band rectangle).
            self._draw_start = (x, y)
            self._draw_end = (x, y)

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        if self._panning and self._disp_scale != 0:
            dx_w = e.position().x() - self._pan_start_widget[0]
            dy_w = e.position().y() - self._pan_start_widget[1]
            self._center_x = self._pan_start_center[0] - dx_w / self._disp_scale
            self._center_y = self._pan_start_center[1] - dy_w / self._disp_scale
            self.update()
            return
        if self._draw_start is not None and self._disp_scale != 0:
            x = self._origin_x + (e.position().x() - self._disp_x) / self._disp_scale
            y = self._origin_y + (e.position().y() - self._disp_y) / self._disp_scale
            self._draw_end = (
                max(0.0, min(float(self._frame_w), x)),
                max(0.0, min(float(self._frame_h), y)),
            )
            self.update()

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        if self._panning and e.button() == self._pan_button:
            self._panning = False
            self._pan_button = Qt.MouseButton.NoButton
            if self._saved_cursor is not None:
                self.setCursor(self._saved_cursor)
                self._saved_cursor = None
            else:
                self.unsetCursor()
            return
        if (e.button() == Qt.MouseButton.LeftButton
                and self._draw_start is not None):
            sx, sy = self._draw_start
            ex, ey = self._draw_end
            self._draw_start = None
            self._draw_end = None
            # Threshold (~12 widget pixels) decides click vs drag.
            min_drag_src = 12.0 / max(self._disp_scale, 1e-3)
            if abs(ex - sx) < min_drag_src and abs(ey - sy) < min_drag_src:
                # Click — emit point as before.
                self.clicked.emit(QPoint(int(sx), int(sy)))
            else:
                x1, x2 = sorted((sx, ex))
                y1, y2 = sorted((sy, ey))
                self.box_drawn.emit(int(x1), int(y1), int(x2), int(y2))
            self.update()

    def wheelEvent(self, e: QWheelEvent) -> None:
        if self._frame is None or self._disp_scale == 0:
            return
        delta = e.angleDelta().y()
        if delta == 0:
            return
        # Mouse position in original frame coords.
        mx = e.position().x()
        my = e.position().y()
        mox = self._origin_x + (mx - self._disp_x) / self._disp_scale
        moy = self._origin_y + (my - self._disp_y) / self._disp_scale

        factor = 1.25 if delta > 0 else 1.0 / 1.25
        new_zoom = max(1.0, min(10.0, self._zoom * factor))
        if new_zoom == self._zoom:
            return
        self._zoom = new_zoom

        # Layout-after-zoom is fully determined by widget size + zoom; the
        # only freedom is centre. Solve for centre s.t. (mox, moy) maps to
        # (mx, my).
        ww, wh = self.width(), self.height()
        sub_w = self._frame_w / new_zoom
        sub_h = self._frame_h / new_zoom
        new_scale = min(ww / sub_w, wh / sub_h)
        new_dw = int(sub_w * new_scale)
        new_dh = int(sub_h * new_scale)
        new_dx = (ww - new_dw) / 2
        new_dy = (wh - new_dh) / 2
        new_ox = mox - (mx - new_dx) / new_scale
        new_oy = moy - (my - new_dy) / new_scale
        self._center_x = new_ox + sub_w / 2
        self._center_y = new_oy + sub_h / 2
        self.update()
        e.accept()

    def mouseDoubleClickEvent(self, e: QMouseEvent) -> None:
        # Reset zoom on double-click.
        self.reset_zoom()


class ProcessLogDialog(QDialog):
    """Streams stdout/stderr from a long-running subprocess into a log
    pane. Close button is enabled only after the process finishes."""

    def __init__(self, title: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(820, 520)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setStyleSheet(
            "font-family: monospace; background: #111; color: #ddd;")
        self.btn_close = QPushButton("Close")
        self.btn_close.setEnabled(False)
        self.btn_close.clicked.connect(self.accept)
        layout = QVBoxLayout()
        layout.addWidget(self.log, stretch=1)
        layout.addWidget(self.btn_close)
        self.setLayout(layout)
        self._exit_code: int | None = None

    def append(self, text: str) -> None:
        # tqdm uses \r to overwrite — convert to \n so progress lines
        # accumulate (spammy but readable, no fancy carriage handling).
        text = text.replace("\r", "\n")
        for line in text.split("\n"):
            if not line:
                continue
            self.log.appendPlainText(line)
        sb = self.log.verticalScrollBar()
        sb.setValue(sb.maximum())

    def finish(self, exit_code: int) -> None:
        self._exit_code = exit_code
        self.append(f"\n--- exit code {exit_code} ---")
        self.btn_close.setEnabled(True)
        self.btn_close.setDefault(True)
        if exit_code == 0:
            self.btn_close.setText("Close")
        else:
            self.btn_close.setText("Close (failed)")

    def exit_code(self) -> int | None:
        return self._exit_code


class DetectDialog(QDialog):
    """Settings for re-running detect.py."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Detect — settings")
        self.combo_model = QComboBox()
        for m in ("yolov8n-pose.pt", "yolov8s-pose.pt", "yolov8m-pose.pt"):
            self.combo_model.addItem(m)
        self.combo_model.setCurrentText("yolov8s-pose.pt")
        self.spin_imgsz = QSpinBox()
        self.spin_imgsz.setRange(320, 2560)
        self.spin_imgsz.setSingleStep(64)
        self.spin_imgsz.setValue(1280)
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.05, 0.95)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.25)
        self.chk_shinai = QCheckBox(
            "Detect shinai (extra YOLO pass — COCO baseball-bat class)")
        self.spin_shinai_conf = QDoubleSpinBox()
        self.spin_shinai_conf.setRange(0.02, 0.95)
        self.spin_shinai_conf.setSingleStep(0.02)
        self.spin_shinai_conf.setValue(0.10)
        self.spin_shinai_conf.setEnabled(False)
        self.chk_shinai.toggled.connect(self.spin_shinai_conf.setEnabled)

        form = QFormLayout()
        form.addRow("Pose model:", self.combo_model)
        form.addRow("Inference size:", self.spin_imgsz)
        form.addRow("Person confidence:", self.spin_conf)
        form.addRow("", self.chk_shinai)
        form.addRow("Shinai confidence:", self.spin_shinai_conf)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        layout = QVBoxLayout()
        layout.addLayout(form)
        warn = QLabel(
            "Re-running detection will overwrite the sidecar (.det.pkl).\n"
            "Existing edits (.det.edit.pkl) reference frame indices, so they\n"
            "will load against the new sidecar but assignments may shift if\n"
            "detection results differ.")
        warn.setStyleSheet("color: #b88; padding-top: 8px;")
        layout.addWidget(warn)
        layout.addWidget(bb)
        self.setLayout(layout)
        self.resize(540, 280)

    def values(self) -> dict:
        return {
            "model": self.combo_model.currentText(),
            "imgsz": self.spin_imgsz.value(),
            "conf": self.spin_conf.value(),
            "detect_shinai": self.chk_shinai.isChecked(),
            "shinai_conf": self.spin_shinai_conf.value(),
        }


class RenderDialog(QDialog):
    """Settings for running render.py from the editor."""

    PRESETS = [
        ("4K (3840×2160)", 3840, 2160),
        ("1440p (2560×1440)", 2560, 1440),
        ("1080p (1920×1080)", 1920, 1080),
        ("720p (1280×720)", 1280, 720),
        ("480p preview (854×480)", 854, 480),
        ("Custom…", None, None),
    ]

    # Per-segment duration cap. None = render the whole segment.
    LIMIT_PRESETS = [
        ("No limit", None),
        ("180 s — YouTube Short", 180),
        ("240 s — Suno hook", 240),
        ("Custom…", -1),
    ]

    def __init__(self, default_out: Path, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Render — settings")
        s = Settings.get_instance()
        self.combo_preset = QComboBox()
        for name, _, _ in self.PRESETS:
            self.combo_preset.addItem(name)
        self.combo_preset.currentIndexChanged.connect(self._on_preset)
        self.spin_w = QSpinBox()
        self.spin_w.setRange(320, 7680); self.spin_w.setSingleStep(2)
        self.spin_h = QSpinBox()
        self.spin_h.setRange(180, 4320); self.spin_h.setSingleStep(2)
        self.spin_smooth = QSpinBox()
        self.spin_smooth.setRange(0, 300); self.spin_smooth.setSuffix(" frames")
        self.combo_limit = QComboBox()
        for name, _ in self.LIMIT_PRESETS:
            self.combo_limit.addItem(name)
        self.combo_limit.currentIndexChanged.connect(self._on_limit_preset)
        self.spin_limit = QSpinBox()
        self.spin_limit.setRange(1, 7200); self.spin_limit.setSuffix(" s")
        self.chk_overlay = QCheckBox("Draw A/B box overlay (debug)")
        self._load_settings(s)
        out_dir = s.get("render_out_dir")
        if out_dir and Path(out_dir).is_dir():
            default_out = Path(out_dir) / default_out.name
        self.edit_out = QLineEdit(str(default_out))
        btn_browse = QPushButton("Browse…")
        btn_browse.clicked.connect(self._browse)

        size_row = QHBoxLayout()
        size_row.addWidget(self.spin_w)
        size_row.addWidget(QLabel("×"))
        size_row.addWidget(self.spin_h)
        limit_row = QHBoxLayout()
        limit_row.addWidget(self.combo_limit, stretch=1)
        limit_row.addWidget(self.spin_limit)
        out_row = QHBoxLayout()
        out_row.addWidget(self.edit_out, stretch=1)
        out_row.addWidget(btn_browse)

        form = QFormLayout()
        form.addRow("Preset:", self.combo_preset)
        form.addRow("Resolution:", size_row)
        form.addRow("Smoothing:", self.spin_smooth)
        form.addRow("Max length:", limit_row)
        form.addRow("", self.chk_overlay)
        form.addRow("Output:", out_row)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        layout = QVBoxLayout()
        layout.addLayout(form)
        layout.addWidget(bb)
        self.setLayout(layout)
        self.resize(560, 280)
        self._on_preset()
        self._on_limit_preset()

    def _load_settings(self, s: "Settings") -> None:
        """Restore the last-used render options from the config file."""
        def _clamp_idx(val, options) -> int:
            try:
                i = int(val)
            except (TypeError, ValueError):
                return 0
            return i if 0 <= i < len(options) else 0

        self.combo_preset.setCurrentIndex(
            _clamp_idx(s.get("render_preset"), self.PRESETS))
        self.spin_w.setValue(int(s.get("render_width")))
        self.spin_h.setValue(int(s.get("render_height")))
        self.spin_smooth.setValue(int(s.get("render_smooth")))
        self.combo_limit.setCurrentIndex(
            _clamp_idx(s.get("render_limit_preset"), self.LIMIT_PRESETS))
        self.spin_limit.setValue(int(s.get("render_limit_sec")))
        self.chk_overlay.setChecked(bool(s.get("render_overlay")))

    def save_settings(self) -> None:
        """Persist the current widget state — one write, on OK."""
        Settings.get_instance().update({
            "render_preset": self.combo_preset.currentIndex(),
            "render_width": self.spin_w.value(),
            "render_height": self.spin_h.value(),
            "render_smooth": self.spin_smooth.value(),
            "render_limit_preset": self.combo_limit.currentIndex(),
            "render_limit_sec": self.spin_limit.value(),
            "render_overlay": self.chk_overlay.isChecked(),
            "render_out_dir": str(Path(self.edit_out.text()).parent),
        })

    def _on_limit_preset(self) -> None:
        _, secs = self.LIMIT_PRESETS[self.combo_limit.currentIndex()]
        if secs is None:
            self.spin_limit.setEnabled(False)
        elif secs < 0:                      # Custom…
            self.spin_limit.setEnabled(True)
        else:
            self.spin_limit.setValue(secs)
            self.spin_limit.setEnabled(False)

    def _on_preset(self) -> None:
        idx = self.combo_preset.currentIndex()
        _, w, h = self.PRESETS[idx]
        if w is None:
            self.spin_w.setEnabled(True)
            self.spin_h.setEnabled(True)
        else:
            self.spin_w.setValue(w)
            self.spin_h.setValue(h)
            self.spin_w.setEnabled(False)
            self.spin_h.setEnabled(False)

    def _browse(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Output video", self.edit_out.text(),
            "MP4 video (*.mp4);;All files (*)")
        if path:
            self.edit_out.setText(path)

    def values(self) -> dict:
        _, secs = self.LIMIT_PRESETS[self.combo_limit.currentIndex()]
        limit_sec = None if secs is None else self.spin_limit.value()
        return {
            "width": self.spin_w.value(),
            "height": self.spin_h.value(),
            "smooth": self.spin_smooth.value(),
            "limit_sec": limit_sec,
            "overlay": self.chk_overlay.isChecked(),
            "out": Path(self.edit_out.text()),
        }


class SettingsDialog(QDialog):
    """User-preference dialog. Reads/writes the global Settings instance."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        s = Settings.get_instance()

        self.chk_pan_inv = QCheckBox(
            "Invert timeline wheel pan direction\n"
            "(default: wheel up = forward in time)")
        self.chk_pan_inv.setChecked(bool(s.get("wheel_pan_inverted")))

        self.chk_zoom_inv = QCheckBox(
            "Invert ctrl+wheel zoom direction\n"
            "(default: wheel up = zoom in)")
        self.chk_zoom_inv.setChecked(bool(s.get("wheel_zoom_inverted")))

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        layout = QVBoxLayout()
        section = QLabel("Timeline mouse wheel")
        section.setStyleSheet(
            "font-weight: bold; padding-top: 4px; color: #ddd;")
        layout.addWidget(section)
        layout.addWidget(self.chk_pan_inv)
        layout.addWidget(self.chk_zoom_inv)
        layout.addStretch(1)
        layout.addWidget(bb)
        self.setLayout(layout)
        self.resize(440, 220)

    def values(self) -> dict:
        return {
            "wheel_pan_inverted": self.chk_pan_inv.isChecked(),
            "wheel_zoom_inverted": self.chk_zoom_inv.isChecked(),
        }


class EditWindow(QMainWindow):
    def __init__(self, video_path: Path | None = None,
                 sidecar_path: Path | None = None) -> None:
        super().__init__()
        self.MAX_UNDO = 50
        self._reset_session_state()
        # Playback timer is created once and re-tuned per session.
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._on_play_tick)
        self._play_timer.setInterval(33)
        self._build_ui()
        self._apply_settings_to_widgets()
        if video_path is not None and sidecar_path is not None:
            self.load_session(video_path, sidecar_path)
        else:
            self.setWindowTitle("AImatchan — File → Open Video… (Ctrl+O)")
            self.resize(1400, 900)

    def _reset_session_state(self) -> None:
        """Wipe per-session data so a fresh load starts clean."""
        self.video_path: Path | None = None
        self.sidecar_path: Path | None = None
        self.edit_path: Path | None = None
        self.sidecar: dict | None = None
        self.frames: list = []
        self.start_frame = 0
        self.frame_w = 0
        self.frame_h = 0
        self.cap = None
        self.assignments: list[dict] = []
        self.assign_mode: str | None = None
        self.cur_idx = 0
        self.shinai_pad = SHINAI_PAD_FACTOR
        self.headspace_curve_pts: list[tuple[int, float]] = []
        self.margin_pct = MARGIN_X
        self.segments: list[tuple[int, int]] = []
        self.pending_start: int | None = None
        self.removed_bows: set[int] = set()
        # Manual phantom boxes — user-placed via clicking empty space when
        # a fighter is off-screen. Stored as
        #   {frame_idx: {"A": [x1,y1,x2,y2], "B": [x1,y1,x2,y2]}}
        self.manual_boxes: dict[int, dict[str, list[float]]] = {}
        self.undo_stack: list[tuple] = []
        self.bows: list[int] = []
        self._play_speed = 1

    def load_session(self, video_path: Path,
                     sidecar_path: Path | None = None) -> bool:
        """Load a video + sidecar into this window. Replaces any current
        session. Returns True on success."""
        video_path = Path(video_path).expanduser().resolve()
        if sidecar_path is None:
            sidecar_path = video_path.with_suffix(".det.pkl")
        sidecar_path = Path(sidecar_path).expanduser().resolve()

        try:
            with sidecar_path.open("rb") as f:
                sidecar = pickle.load(f)
        except Exception as e:
            QMessageBox.critical(
                self, "Load error",
                f"Could not read sidecar:\n{sidecar_path}\n\n{e}")
            return False

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            QMessageBox.critical(
                self, "Open failed",
                f"Could not open video:\n{video_path}")
            return False

        # Tear down the previous session.
        if self._play_timer.isActive():
            self._play_timer.stop()
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self._reset_session_state()

        self.video_path = video_path
        self.sidecar_path = sidecar_path
        self.edit_path = sidecar_path.with_suffix(".edit.pkl")
        self.sidecar = sidecar
        self.frames = sidecar["frames"]
        self.start_frame = sidecar["start_frame"]
        self.frame_w = sidecar["width"]
        self.frame_h = sidecar["height"]
        self.cap = cap

        self.assignments = [{"A": None, "B": None} for _ in self.frames]
        if self.edit_path.exists():
            self._load_edits()

        print("detecting bow events...")
        detected = detect_bows(self.frames, self.sidecar["fps"])
        self.bows = [f for f in detected if f not in self.removed_bows]
        if self.removed_bows:
            print(f"  found {len(detected)} bow events, "
                  f"{len(self.bows)} after removing {len(self.removed_bows)} "
                  f"flagged false positives")
        else:
            print(f"  found {len(self.bows)} bow events")

        fps = float(self.sidecar["fps"])
        self._play_timer.setInterval(
            max(1, int(round(1000.0 / max(1.0, fps)))))

        # Reconfigure widgets to the new session.
        self.timeline.set_time_base(fps, self.start_frame)
        self.timeline.configure(len(self.frames), self.bows, self.segments)
        self.timeline.set_assignments(self.assignments)
        self.timeline.set_pending_start(self.pending_start)
        self.headspace_curve.configure(len(self.frames))
        self.headspace_curve.set_points(self.headspace_curve_pts)

        self.setWindowTitle(f"AImatchan — {video_path.name}")
        self._show_frame(0)
        return True

    def open_video_dialog(self) -> None:
        """File → Open Video… handler. Picks a video and loads it,
        running detect first if no sidecar exists yet."""
        if self.sidecar_path is not None:
            self._save_edits()
        path, _ = QFileDialog.getOpenFileName(
            self, "Open video file", "",
            "Video files (*.mp4 *.mov *.MP4 *.MOV *.mkv *.avi);;"
            "All files (*)")
        if not path:
            return
        video = Path(path).expanduser().resolve()
        sidecar = video.with_suffix(".det.pkl")
        if not sidecar.exists():
            ans = QMessageBox.question(
                self, "No detection sidecar",
                f"No detection sidecar found at\n{sidecar}\n\n"
                "Run detection now?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No)
            if ans != QMessageBox.StandardButton.Yes:
                return
            if not _run_detect_standalone(video, sidecar):
                QMessageBox.critical(
                    self, "Detection failed",
                    "Detection did not produce a sidecar.")
                return
        self.load_session(video, sidecar)

    # ---------- UI ----------

    def _build_ui(self) -> None:
        self.resize(1400, 900)

        self.canvas = VideoCanvas()
        self.canvas.clicked.connect(self._on_canvas_click)
        self.canvas.box_drawn.connect(self._on_canvas_box_drawn)

        # Control buttons
        self.btn_assign_a = QPushButton("Assign A (Q)")
        self.btn_assign_b = QPushButton("Assign B (W)")
        self.btn_clear = QPushButton("Clear (E)")
        self.btn_assign_a.setCheckable(True)
        self.btn_assign_b.setCheckable(True)
        self.btn_clear.setCheckable(True)
        self.btn_assign_a.setAutoExclusive(False)
        self.btn_assign_b.setAutoExclusive(False)
        self.btn_clear.setAutoExclusive(False)
        # 3D raised look idle, pressed-in look when active. Each button has
        # a top-light/bottom-dark gradient + matching bevel borders, then
        # the inverse when :checked, plus a small content shift to simulate
        # the button pushing inward.
        def _bevel_qss(light: str, mid: str, dark: str, darkest: str,
                       text_idle: str, text_on: str) -> str:
            return f"""
                QPushButton {{
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 {light}, stop:1 {dark});
                    color: {text_idle};
                    font-weight: bold;
                    padding: 7px 13px;
                    border-top: 2px solid {light};
                    border-left: 2px solid {mid};
                    border-right: 2px solid {dark};
                    border-bottom: 3px solid {darkest};
                    border-radius: 4px;
                }}
                QPushButton:hover {{
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 {light}, stop:1 {mid});
                }}
                QPushButton:checked {{
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 {darkest}, stop:1 {light});
                    color: {text_on};
                    padding-top: 9px;
                    padding-bottom: 5px;
                    border-top: 3px solid {darkest};
                    border-left: 3px solid {dark};
                    border-right: 2px solid {mid};
                    border-bottom: 2px solid {light};
                    border-radius: 4px;
                }}
            """
        self.btn_assign_a.setStyleSheet(_bevel_qss(
            "rgb(255,110,110)", "rgb(220,60,60)", "rgb(160,30,30)",
            "rgb(70,5,5)", "white", "white"))
        self.btn_assign_b.setStyleSheet(_bevel_qss(
            "rgb(140,180,255)", "rgb(70,140,255)", "rgb(30,80,200)",
            "rgb(10,30,90)", "white", "white"))
        self.btn_clear.setStyleSheet(_bevel_qss(
            "rgb(245,245,245)", "rgb(200,200,200)", "rgb(140,140,140)",
            "rgb(70,70,70)", "black", "black"))
        self.btn_assign_a.toggled.connect(self._on_toggle_a)
        self.btn_assign_b.toggled.connect(self._on_toggle_b)
        self.btn_clear.toggled.connect(self._on_toggle_clear)

        self.chk_autojump = QCheckBox("Auto-jump to next change")
        self.chk_autojump.setChecked(True)

        self.btn_prev = QPushButton("◀ Prev (, / Shift+, =1s)")
        self.btn_play = QPushButton("▶ Play (Space)")
        self.combo_speed = QComboBox()
        for label, mult in [("1×", 1), ("2×", 2), ("4×", 4),
                            ("8×", 8), ("16×", 16)]:
            self.combo_speed.addItem(label, mult)
        self.combo_speed.setMaximumWidth(70)
        self.combo_speed.currentIndexChanged.connect(self._on_play_speed_change)
        self.btn_next = QPushButton("Next (. / Shift+. =1s) ▶")
        self.btn_jump_unassigned = QPushButton("Next unassigned (N)")
        self.btn_save = QPushButton("Save (Ctrl+S)")
        self.btn_prev.clicked.connect(lambda: self._step(-1))
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_next.clicked.connect(lambda: self._step(+1))
        self.btn_jump_unassigned.clicked.connect(self._jump_next_unassigned)
        self.btn_save.clicked.connect(self._save_edits)

        # Match-segment controls
        self.btn_match_start = QPushButton("Match start ([)")
        self.btn_match_end = QPushButton("Match end (])")
        self.btn_seg_clear = QPushButton("Clear segments")
        self.btn_jump_bow = QPushButton("Next bow (B)")
        self.btn_match_start.clicked.connect(self._mark_match_start)
        self.btn_match_end.clicked.connect(self._mark_match_end)
        self.btn_seg_clear.clicked.connect(self._clear_segments)
        self.btn_jump_bow.clicked.connect(self._jump_next_bow)

        ctrl_row1 = QHBoxLayout()
        for b in (self.btn_assign_a, self.btn_assign_b, self.btn_clear):
            ctrl_row1.addWidget(b)
        ctrl_row1.addWidget(self.chk_autojump)
        ctrl_row1.addStretch(1)
        for b in (self.btn_prev, self.btn_play, self.combo_speed,
                  self.btn_next, self.btn_jump_unassigned, self.btn_save):
            ctrl_row1.addWidget(b)

        ctrl_row_seg = QHBoxLayout()
        for b in (self.btn_match_start, self.btn_match_end,
                  self.btn_seg_clear, self.btn_jump_bow):
            ctrl_row_seg.addWidget(b)
        ctrl_row_seg.addStretch(1)

        # Timeline + curve are created empty; load_session() reconfigures
        # them with the new clip's frame count and fps.
        self.timeline = Timeline()
        self.timeline.seek.connect(self._on_seek)
        self.timeline.bow_remove.connect(self._on_remove_bow)
        self.headspace_curve = HeadspaceCurve()
        self.timeline.viewport_changed.connect(
            self.headspace_curve.set_viewport)
        self.headspace_curve.curve_changed.connect(
            self._on_headspace_curve_changed)

        # Tightness sliders.
        self.lbl_margin = QLabel(f"Margin {int(self.margin_pct*100)}%")
        self.lbl_margin.setMinimumWidth(110)
        self.sld_margin = QSlider(Qt.Orientation.Horizontal)
        self.sld_margin.setRange(0, 30)              # 0%..30%
        self.sld_margin.setValue(int(self.margin_pct * 100))
        self.sld_margin.valueChanged.connect(self._on_margin)

        self.lbl_shinai = QLabel(f"Sword pad {self.shinai_pad:.2f}")
        self.lbl_shinai.setMinimumWidth(120)
        self.sld_shinai = QSlider(Qt.Orientation.Horizontal)
        self.sld_shinai.setRange(0, 150)             # 0.0..1.5 body-heights
        self.sld_shinai.setValue(int(self.shinai_pad * 100))
        self.sld_shinai.valueChanged.connect(self._on_shinai)

        tight_row = QHBoxLayout()
        tight_row.addWidget(self.lbl_margin)
        tight_row.addWidget(self.sld_margin, stretch=1)
        tight_row.addSpacing(20)
        tight_row.addWidget(self.lbl_shinai)
        tight_row.addWidget(self.sld_shinai, stretch=1)

        lbl_curve = QLabel("Headspace curve (left-click: add/drag · "
                           "right-click point: remove)")
        lbl_curve.setStyleSheet("color: #aaa; padding: 2px 4px;")

        layout = QVBoxLayout()
        layout.addWidget(self.canvas, stretch=1)
        layout.addLayout(ctrl_row1)
        layout.addLayout(ctrl_row_seg)
        layout.addLayout(tight_row)
        layout.addWidget(self.timeline)
        layout.addWidget(lbl_curve)
        layout.addWidget(self.headspace_curve)
        central = QWidget(); central.setLayout(layout)
        self.setCentralWidget(central)

        self.status = QStatusBar(); self.setStatusBar(self.status)
        self._build_menu()

    def _build_menu(self) -> None:
        mb = self.menuBar()
        m_file = mb.addMenu("&File")
        act_open = m_file.addAction("&Open Video…\tCtrl+O")
        act_open.triggered.connect(self.open_video_dialog)
        act_save = m_file.addAction("&Save edits\tCtrl+S")
        act_save.triggered.connect(self._save_edits)
        m_file.addSeparator()
        act_settings = m_file.addAction("&Settings…")
        act_settings.triggered.connect(self._open_settings_dialog)
        m_file.addSeparator()
        act_quit = m_file.addAction("&Quit")
        act_quit.triggered.connect(self.close)

        m_pipe = mb.addMenu("&Pipeline")
        act_detect = m_pipe.addAction("Re-run &Detect…")
        act_detect.triggered.connect(self._open_detect_dialog)
        act_render = m_pipe.addAction("&Render…")
        act_render.triggered.connect(self._open_render_dialog)

    def _open_settings_dialog(self) -> None:
        dlg = SettingsDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        s = Settings.get_instance()
        for k, v in dlg.values().items():
            s.set(k, v)
        self._apply_settings_to_widgets()

    def _apply_settings_to_widgets(self) -> None:
        s = Settings.get_instance()
        self.timeline.set_wheel_options(
            s.get("wheel_pan_inverted"),
            s.get("wheel_zoom_inverted"))

    # ---------- frame handling ----------

    def _read_video_frame(self, frame_abs: int) -> np.ndarray | None:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_abs)
        ok, frame = self.cap.read()
        return frame if ok else None

    def _show_frame(self, idx: int) -> None:
        if not self.frames or self.cap is None:
            return
        idx = max(0, min(len(self.frames) - 1, idx))
        self.cur_idx = idx
        fdata = self.frames[idx]
        frame_abs = fdata["frame_idx"]
        frame = self._read_video_frame(frame_abs)
        if frame is None:
            return
        # Sync the active mode to whichever slot is missing so the cursor
        # color always matches the strip color (state 1=blue strip ⇒ B
        # mode/blue cursor; state 2=red strip ⇒ A mode/red cursor).
        # State 0 (gray) and state 3 (green) leave the mode alone.
        state_now = self._frame_state(idx)
        if state_now == 1 and self.assign_mode != "B":
            self._apply_mode("B")
        elif state_now == 2 and self.assign_mode != "A":
            self._apply_mode("A")
        self.canvas.set_frame(frame)
        self.canvas.set_detections(fdata["boxes"], fdata["kpts"])
        a = self.assignments[idx]["A"]
        b = self.assignments[idx]["B"]
        self.canvas.set_assignments(a, b)
        # Phantom boxes for slots that are unassigned but bracketed by real
        # assignments — interpolated for crop computation; shown dashed.
        ba, _, ia = self._resolve_slot(idx, "A")
        bb, _, ib = self._resolve_slot(idx, "B")
        self.canvas.set_phantoms(ba if ia else None, bb if ib else None)
        # Shinai (bat-class) detections from the optional second pass.
        self.canvas.set_shinai(fdata.get("shinai_boxes"),
                               fdata.get("shinai_confs"))
        # White-marking blobs from detect_markings.py (optional).
        self.canvas.set_markings(fdata.get("markings"))
        self.canvas.set_crop(self._compute_crop(idx))
        self.timeline.set_position(idx)
        self.headspace_curve.set_position(idx)
        n_assigned = sum(
            1 for x in self.assignments
            if x["A"] is not None and x["B"] is not None
        )
        collision = a is not None and a == b
        warn = "  ⚠ COLLISION (A==B)" if collision else ""
        self.status.showMessage(
            f"frame {idx+1}/{len(self.frames)}  "
            f"(abs {frame_abs})   "
            f"{len(fdata['boxes'])} detections   "
            f"A={a} B={b}{warn}   "
            f"both assigned: {n_assigned}/{len(self.frames)}   "
            f"mode={self.assign_mode or '-'}"
        )

    def _last_real_size(self, slot: str) -> tuple[float, float] | None:
        """Find the most recent (or next) real assignment box size for a
        slot, to size manual phantoms similarly. None if no real exists."""
        for j in list(range(self.cur_idx, -1, -1)) + list(
                range(self.cur_idx + 1, len(self.frames))):
            a = self.assignments[j].get(slot)
            if a is not None:
                bs = self.frames[j]["boxes"]
                if a < len(bs):
                    bx = bs[a]
                    return float(bx[2] - bx[0]), float(bx[3] - bx[1])
        return None

    def _on_canvas_box_drawn(self, x1: int, y1: int,
                             x2: int, y2: int) -> None:
        """A click-and-drag rectangle was drawn on the canvas — turn it
        into a manual phantom box for the active slot."""
        if self.assign_mode not in ("A", "B") or not self.frames:
            return
        slot = self.assign_mode
        self._snapshot()
        self.manual_boxes.setdefault(self.cur_idx, {})[slot] = [
            float(x1), float(y1), float(x2), float(y2)]
        # Drawing a phantom takes precedence over any prior real assignment
        # on this frame.
        self.assignments[self.cur_idx][slot] = None
        self.timeline.set_assignments(self.assignments)
        self._show_frame(self.cur_idx)
        self.status.showMessage(
            f"drew manual {slot} phantom: ({x1},{y1})–({x2},{y2}) "
            f"on frame {self.cur_idx}", 3000)

    def _place_manual_phantom(self, x: float, y: float, slot: str) -> None:
        """Place a manual phantom box for `slot` centered at (x, y), sized
        like the last real assignment for the slot (or a fallback if
        none)."""
        size = self._last_real_size(slot)
        if size is None:
            size = (self.frame_w * 0.05, self.frame_h * 0.5)
        bw, bh = size
        bx1 = max(0.0, x - bw / 2)
        by1 = max(0.0, y - bh / 2)
        bx2 = min(float(self.frame_w), x + bw / 2)
        by2 = min(float(self.frame_h), y + bh / 2)
        self._snapshot()
        self.manual_boxes.setdefault(self.cur_idx, {})[slot] = [
            float(bx1), float(by1), float(bx2), float(by2)]
        self.assignments[self.cur_idx][slot] = None
        self.timeline.set_assignments(self.assignments)
        self._show_frame(self.cur_idx)
        self.status.showMessage(
            f"placed manual {slot} phantom on frame {self.cur_idx} "
            f"({int(bx1)},{int(by1)})–({int(bx2)},{int(by2)})", 3000)

    def _resolve_slot(self, idx: int, slot: str
                      ) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
        """Return (box, kpts, is_interp) for `slot` on frame `idx`.
        - If the slot is assigned, return the real detection (is_interp=False).
        - If bracketed by real assignments on both sides, linear interpolate.
        - If only prev or only next real exists, forward/backward-fill and
          stake the outer edge at the source frame's side so the crop holds
          there until the fighter re-enters.
        - Else (no real on either side) return (None, None, False).
        """
        asg = self.assignments[idx].get(slot)
        boxes = self.frames[idx]["boxes"]
        kpts = self.frames[idx]["kpts"]
        if asg is not None and asg < len(boxes):
            return boxes[asg], kpts[asg], False
        # Manual phantom box placed by the user via empty-click.
        if idx in self.manual_boxes and slot in self.manual_boxes[idx]:
            box = np.asarray(self.manual_boxes[idx][slot], dtype=np.float32)
            # Synthesised low-confidence keypoints — wrist-based shinai pad
            # won't engage, but headspace + bbox-based crop math works.
            ksyn = np.zeros((17, 3), dtype=np.float32)
            return box, ksyn, True
        prev = prev_a = None
        for j in range(idx - 1, -1, -1):
            a = self.assignments[j].get(slot)
            if a is not None:
                jboxes = self.frames[j]["boxes"]
                if a < len(jboxes):
                    prev = j; prev_a = a
                    break
        nxt = nxt_a = None
        for j in range(idx + 1, len(self.frames)):
            a = self.assignments[j].get(slot)
            if a is not None:
                jboxes = self.frames[j]["boxes"]
                if a < len(jboxes):
                    nxt = j; nxt_a = a
                    break
        if prev is not None and nxt is not None:
            bp = self.frames[prev]["boxes"][prev_a]
            bn = self.frames[nxt]["boxes"][nxt_a]
            kp = self.frames[prev]["kpts"][prev_a]
            kn = self.frames[nxt]["kpts"][nxt_a]
            t = (idx - prev) / (nxt - prev)
            return (bp * (1 - t) + bn * t).astype(np.float32), \
                   (kp * (1 - t) + kn * t).astype(np.float32), True
        if prev is not None:
            return (self.frames[prev]["boxes"][prev_a].astype(
                np.float32).copy(),
                self.frames[prev]["kpts"][prev_a].astype(
                    np.float32).copy(), True)
        if nxt is not None:
            return (self.frames[nxt]["boxes"][nxt_a].astype(
                np.float32).copy(),
                self.frames[nxt]["kpts"][nxt_a].astype(
                    np.float32).copy(), True)
        return None, None, False

    def _compute_crop(self, idx: int) -> tuple[int, int, int, int] | None:
        if not self.frames:
            return None
        ba, ka, _ = self._resolve_slot(idx, "A")
        bb, kb, _ = self._resolve_slot(idx, "B")
        fdata = self.frames[idx]
        return crop_for_pair(
            ba, bb, ka, kb, self.frame_w, self.frame_h,
            shinai_pad=self.shinai_pad,
            headspace=self.headspace_curve.value_at(idx),
            margin_x=self.margin_pct,
            margin_y_top=self.margin_pct,
            margin_y_bot=self.margin_pct * 0.3,
            shinai_boxes=fdata.get("shinai_boxes"),
            shinai_confs=fdata.get("shinai_confs"),
        )

    def _on_margin(self, v: int) -> None:
        self.margin_pct = v / 100.0
        self.lbl_margin.setText(f"Margin {v}%")
        self.canvas.set_crop(self._compute_crop(self.cur_idx))

    def _on_shinai(self, v: int) -> None:
        self.shinai_pad = v / 100.0
        self.lbl_shinai.setText(f"Sword pad {self.shinai_pad:.2f}")
        self.canvas.set_crop(self._compute_crop(self.cur_idx))

    def _on_headspace_curve_changed(self) -> None:
        self.headspace_curve_pts = self.headspace_curve.points()
        self.canvas.set_crop(self._compute_crop(self.cur_idx))

    # ---------- assignment logic ----------

    def _on_toggle_a(self, checked: bool) -> None:
        self._set_mode("A" if checked else None)

    def _on_toggle_b(self, checked: bool) -> None:
        self._set_mode("B" if checked else None)

    def _on_toggle_clear(self, checked: bool) -> None:
        self._set_mode("X" if checked else None)

    def _apply_mode(self, mode: str | None) -> None:
        """Set assign_mode + sync buttons + cursor. Does NOT call
        _show_frame, so it's safe to call from inside _show_frame."""
        self.assign_mode = mode
        for btn, want in ((self.btn_assign_a, mode == "A"),
                          (self.btn_assign_b, mode == "B"),
                          (self.btn_clear, mode == "X")):
            if btn.isChecked() != want:
                btn.blockSignals(True)
                btn.setChecked(want)
                btn.blockSignals(False)
        self.btn_assign_a.setText(
            "● ASSIGNING A — click target"
            if mode == "A" else "Assign A (Q)")
        self.btn_assign_b.setText(
            "● ASSIGNING B — click target"
            if mode == "B" else "Assign B (W)")
        self.btn_clear.setText(
            "● CLEAR — click colored box"
            if mode == "X" else "Clear (E)")
        if mode is None:
            self.canvas.unsetCursor()
        elif mode == "A":
            self.canvas.setCursor(_make_crosshair_cursor(QColor(255, 50, 50)))
        elif mode == "B":
            self.canvas.setCursor(_make_crosshair_cursor(QColor(50, 120, 255)))
        elif mode == "X":
            self.canvas.setCursor(_make_x_cursor())

    def _set_mode(self, mode: str | None) -> None:
        self._apply_mode(mode)
        self._show_frame(self.cur_idx)  # refresh status

    def _on_canvas_click(self, p: QPoint) -> None:
        if self.assign_mode is None or not self.frames:
            return
        fdata = self.frames[self.cur_idx]
        boxes = fdata["boxes"]
        if len(boxes) == 0:
            return
        x, y = p.x(), p.y()

        if self.assign_mode == "X":
            # Click an assigned A or B box to clear that slot (smallest
            # containing assigned box wins on overlap).
            cands = []
            for slot in ("A", "B"):
                idx = self.assignments[self.cur_idx].get(slot)
                if idx is None or idx >= len(boxes):
                    continue
                box = boxes[idx]
                if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
                    area = (box[2] - box[0]) * (box[3] - box[1])
                    cands.append((area, slot))
            if not cands:
                return
            cands.sort()
            self._clear_and_propagate(self.cur_idx, cands[0][1])
            return

        # Assign mode: smallest box containing the click.
        candidates = []
        for i, box in enumerate(boxes):
            if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
                area = (box[2] - box[0]) * (box[3] - box[1])
                candidates.append((area, i))
        if not candidates:
            # Empty click in assign mode → manual phantom box, staked to
            # the nearest left/right source-frame edge.
            self._place_manual_phantom(x, y, self.assign_mode)
            return
        candidates.sort()
        chosen = candidates[0][1]
        if len(candidates) > 1:
            others = ",".join(str(c[1]) for c in candidates[1:])
            self.status.showMessage(
                f"click hit {len(candidates)} overlapping boxes; chose "
                f"smallest: det {chosen} (others: {others})", 2500)
        self._assign_and_propagate(self.cur_idx, self.assign_mode, chosen)

    def _assign_and_propagate(self, idx: int, slot: str, det_idx: int) -> None:
        # If the frame was completely empty before this click, auto-flip the
        # cursor to the other slot afterwards so the user can immediately
        # click the other fighter without reaching for Q/W.
        was_grey = (self.assignments[idx].get("A") is None
                    and self.assignments[idx].get("B") is None)
        self._snapshot()
        other = "B" if slot == "A" else "A"
        # Set on current frame. If the other slot already points to the same
        # det here, clear it — same person can't be both fighters.
        if self.assignments[idx].get(other) == det_idx:
            self.assignments[idx][other] = None
        self.assignments[idx][slot] = det_idx
        # Propagate forward, excluding whatever det the other slot is currently
        # assigned to on each frame so the two chains don't collide.
        prev_box = self.frames[idx]["boxes"][det_idx].copy()
        last_filled = idx
        for j in range(idx + 1, len(self.frames)):
            boxes = self.frames[j]["boxes"]
            if len(boxes) == 0:
                break
            ious = np.array([iou(prev_box, b) for b in boxes])
            other_idx = self.assignments[j].get(other)
            if other_idx is not None and 0 <= other_idx < len(ious):
                ious[other_idx] = -1.0
            best = int(np.argmax(ious))
            if ious[best] < IOU_PROPAGATE_MIN:
                break
            self.assignments[j][slot] = best
            prev_box = boxes[best].copy()
            last_filled = j
        propagated = last_filled - idx
        fps = float(self.sidecar.get("fps", 30.0))
        secs = propagated / max(1.0, fps)
        self.timeline.set_assignments(self.assignments)
        if was_grey:
            self._set_mode(other)
        if self.chk_autojump.isChecked():
            # Only jump when the click made this frame GREEN (both slots
            # assigned). Otherwise stay put so the user can fill the other
            # slot. When green, skip to the end of the green run + 1, i.e.
            # the next frame that needs work.
            n = len(self.frames)
            if self._frame_state(self.cur_idx) == 3:
                target = self.cur_idx
                while target + 1 < n and self._frame_state(target + 1) == 3:
                    target += 1
                target = min(target + 1, n - 1)
                if target != self.cur_idx:
                    self._show_frame(target)
                    self.status.showMessage(
                        f"{slot} assigned at frame {idx}, propagated "
                        f"{propagated} frames ({secs:.1f}s) — frame is "
                        f"green, jumped past green run to frame {target}",
                        5000)
                    return
        self._show_frame(self.cur_idx)
        self.status.showMessage(
            f"{slot} assigned at frame {idx}, propagated "
            f"{propagated} frames ({secs:.1f}s) — staying", 4000)

    # ---------- undo ----------

    def _snapshot(self) -> None:
        snap = (
            copy.deepcopy(self.assignments),
            copy.deepcopy(self.segments),
            self.pending_start,
            list(self.headspace_curve_pts),
            copy.deepcopy(self.manual_boxes),
        )
        self.undo_stack.append(snap)
        if len(self.undo_stack) > self.MAX_UNDO:
            self.undo_stack.pop(0)

    def _undo(self) -> None:
        if not self.undo_stack:
            self.status.showMessage("nothing to undo", 2000)
            return
        a, s, p, hc, mb = self.undo_stack.pop()
        self.assignments = a
        self.segments = s
        self.pending_start = p
        self.headspace_curve_pts = hc
        self.manual_boxes = mb
        self.timeline.set_assignments(self.assignments)
        self.timeline.configure(len(self.frames), self.bows, self.segments)
        self.timeline.set_pending_start(self.pending_start)
        self.headspace_curve.set_points(self.headspace_curve_pts)
        self._show_frame(self.cur_idx)
        self.status.showMessage(
            f"undid one step ({len(self.undo_stack)} left)", 2000)

    def _frame_state(self, i: int) -> int:
        # 0=none, 1=B missing (A only), 2=A missing (B only), 3=both
        a = self.assignments[i]["A"]
        b = self.assignments[i]["B"]
        if a is None and b is None:
            return 0
        if b is None:
            return 1
        if a is None:
            return 2
        return 3

    def _next_state_change(self, from_idx: int) -> int | None:
        # Land on the LAST frame of the current run (the edge), not the
        # first frame of the next run. Returns None if we're already at
        # the edge or the run extends to the end of the clip.
        n = len(self.assignments)
        if from_idx >= n - 1:
            return None
        cur = self._frame_state(from_idx)
        for j in range(from_idx + 1, n):
            if self._frame_state(j) != cur:
                edge = j - 1
                return edge if edge > from_idx else None
        return None

    def _clear_and_propagate(self, idx: int, slot: str) -> None:
        cur = self.assignments[idx].get(slot)
        if cur is None:
            return
        boxes_cur = self.frames[idx]["boxes"]
        if cur >= len(boxes_cur):
            self._snapshot()
            self.assignments[idx][slot] = None
            self.timeline.set_assignments(self.assignments)
            self._show_frame(self.cur_idx)
            return
        self._snapshot()
        prev_box = boxes_cur[cur].copy()
        self.assignments[idx][slot] = None
        # Walk forward, clearing the slot as long as the assigned detection
        # is still IoU-linked to the chain we just broke.
        for j in range(idx + 1, len(self.frames)):
            a_idx = self.assignments[j].get(slot)
            if a_idx is None:
                break
            boxes = self.frames[j]["boxes"]
            if a_idx >= len(boxes):
                break
            cand_box = boxes[a_idx]
            if iou(prev_box, cand_box) < IOU_PROPAGATE_MIN:
                break
            self.assignments[j][slot] = None
            prev_box = cand_box.copy()
        self.timeline.set_assignments(self.assignments)
        self._show_frame(self.cur_idx)

    # ---------- navigation ----------

    def _step(self, delta: int) -> None:
        self._show_frame(self.cur_idx + delta)

    def _step_seconds(self) -> int:
        return max(1, int(round(float(self.sidecar.get("fps", 30.0)))))

    def _toggle_play(self) -> None:
        if self._play_timer.isActive():
            self._stop_play()
        else:
            # If parked at the very end, restart from beginning.
            if self.cur_idx >= len(self.frames) - 1:
                self._show_frame(0)
            self._play_timer.start()
            self.btn_play.setText("■ Stop (Space)")

    def _stop_play(self) -> None:
        if self._play_timer.isActive():
            self._play_timer.stop()
        self.btn_play.setText("▶ Play (Space)")

    def _on_play_tick(self) -> None:
        if self.cur_idx >= len(self.frames) - 1:
            self._stop_play()
            return
        step = max(1, int(getattr(self, "_play_speed", 1)))
        self._show_frame(self.cur_idx + step)

    def _on_play_speed_change(self) -> None:
        self._play_speed = int(self.combo_speed.currentData() or 1)
        if self._play_timer.isActive():
            self.status.showMessage(
                f"play speed: {self._play_speed}×", 1500)

    def _on_seek(self, val: int) -> None:
        self._show_frame(val)

    def _jump_next_unassigned(self) -> None:
        for j in range(self.cur_idx + 1, len(self.frames)):
            a = self.assignments[j]["A"]
            b = self.assignments[j]["B"]
            if a is None or b is None:
                self._show_frame(j)
                return
        self.status.showMessage("no unassigned frames after current", 3000)

    def _jump_next_bow(self) -> None:
        for f in self.bows:
            if f > self.cur_idx:
                self._show_frame(f)
                return
        self.status.showMessage("no bow events after current", 3000)

    def _jump_end_of_run(self) -> None:
        target = self._next_state_change(self.cur_idx)
        if target is None or target == self.cur_idx:
            self.status.showMessage(
                "already at end of run (or run extends to end of clip)", 2500)
            return
        self._show_frame(target)
        self.status.showMessage(
            f"jumped to end of run at frame {target}", 2500)

    def _on_remove_bow(self, frame: int) -> None:
        if frame not in self.bows:
            return
        self.bows.remove(frame)
        self.removed_bows.add(frame)
        self.timeline.configure(len(self.frames), self.bows, self.segments)
        self.status.showMessage(
            f"removed bow marker at frame {frame} "
            f"({len(self.bows)} remaining)", 2500)

    # ---------- match segments ----------

    def _mark_match_start(self) -> None:
        self._snapshot()
        self.pending_start = self.cur_idx
        self.timeline.set_pending_start(self.pending_start)
        self.status.showMessage(
            f"match start set at frame {self.cur_idx} — now scrub to end + press ]",
            4000)

    def _mark_match_end(self) -> None:
        if self.pending_start is None:
            self.status.showMessage(
                "no pending start — press [ first to mark match start", 3000)
            return
        s, e = self.pending_start, self.cur_idx
        if e <= s:
            self.status.showMessage(
                "end must come after start", 3000)
            return
        self._snapshot()
        self.segments.append((s, e))
        self.segments.sort()
        self.pending_start = None
        self.timeline.set_pending_start(None)
        self.timeline.configure(len(self.frames), self.bows, self.segments)
        self.status.showMessage(
            f"match segment {s}..{e} added ({len(self.segments)} total)", 3000)

    def _clear_segments(self) -> None:
        ans = QMessageBox.question(
            self, "clear", "Clear all match segments?")
        if ans == QMessageBox.StandardButton.Yes:
            self._snapshot()
            self.segments.clear()
            self.pending_start = None
            self.timeline.set_pending_start(None)
            self.timeline.configure(len(self.frames), self.bows, self.segments)

    # ---------- pipeline subprocesses ----------

    def _run_subprocess(self, title: str, args: list[str],
                        on_success: callable | None = None) -> None:
        """Run a python subprocess; stream output to a modal log dialog."""
        import sys as _sys
        dlg = ProcessLogDialog(title, self)
        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)

        def _on_out():
            data = bytes(proc.readAllStandardOutput()).decode(
                "utf-8", errors="replace")
            dlg.append(data)

        def _on_done(code: int, _status):
            dlg.finish(code)
            if code == 0 and on_success is not None:
                try:
                    on_success()
                except Exception as e:
                    dlg.append(f"\npost-success step failed: {e}")

        proc.readyReadStandardOutput.connect(_on_out)
        proc.finished.connect(_on_done)
        dlg.append(f"$ {_sys.executable} " + " ".join(args) + "\n")
        proc.start(_sys.executable, args)
        dlg.exec()
        if proc.state() != QProcess.ProcessState.NotRunning:
            proc.kill()
            proc.waitForFinished(2000)

    def _open_detect_dialog(self) -> None:
        if self.video_path is None:
            QMessageBox.information(
                self, "No video loaded",
                "Open a video first (File → Open Video…) before re-running "
                "detection.")
            return
        dlg = DetectDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        v = dlg.values()
        args = [
            "detect.py",
            str(self.video_path),
            "--model", v["model"],
            "--imgsz", str(v["imgsz"]),
            "--conf", f"{v['conf']:.2f}",
            "--out", str(self.sidecar_path),
        ]
        if v["detect_shinai"]:
            args += ["--detect-shinai",
                     "--shinai-conf", f"{v['shinai_conf']:.2f}"]
        self._run_subprocess(
            "Running detect.py…", args,
            on_success=self._reload_sidecar)

    def _open_render_dialog(self) -> None:
        if self.video_path is None or self.edit_path is None:
            QMessageBox.information(
                self, "No video loaded",
                "Open a video first (File → Open Video…) before rendering.")
            return
        # Save current edits first so render reads the latest.
        self._save_edits()
        default_out = self.edit_path.with_suffix(".out.mp4")
        dlg = RenderDialog(default_out, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        dlg.save_settings()
        v = dlg.values()
        args = [
            "render.py",
            str(self.video_path),
            str(self.sidecar_path),
            str(self.edit_path),
            "--out", str(v["out"]),
            "--width", str(v["width"]),
            "--height", str(v["height"]),
            "--smooth", str(v["smooth"]),
        ]
        if v["limit_sec"]:
            args += ["--limit-sec", str(v["limit_sec"])]
        if v["overlay"]:
            args += ["--overlay-boxes"]
        self._run_subprocess("Running render.py…", args)

    def _reload_sidecar(self) -> None:
        """Re-read the sidecar from disk after a successful re-detect, then
        rebuild detection-dependent state without losing assignments/edits."""
        with self.sidecar_path.open("rb") as f:
            self.sidecar = pickle.load(f)
        self.frames = self.sidecar["frames"]
        # Frame count may have changed if the user altered start/duration in
        # detect — pad/truncate assignments to match.
        new_n = len(self.frames)
        if len(self.assignments) < new_n:
            self.assignments += [{"A": None, "B": None}
                                 for _ in range(new_n - len(self.assignments))]
        elif len(self.assignments) > new_n:
            self.assignments = self.assignments[:new_n]
        # Re-detect bow events on the new frames.
        detected = detect_bows(self.frames, self.sidecar["fps"])
        self.bows = [f for f in detected if f not in self.removed_bows]
        self.timeline.configure(len(self.frames), self.bows, self.segments)
        self.timeline.set_assignments(self.assignments)
        self.headspace_curve.configure(len(self.frames))
        self._show_frame(min(self.cur_idx, new_n - 1))
        self.status.showMessage(
            f"sidecar reloaded — {new_n} frames, {len(self.bows)} bow events",
            3000)

    # ---------- persistence ----------

    def _save_edits(self) -> None:
        if self.edit_path is None:
            return
        payload = {
            "video_path": str(self.video_path),
            "sidecar_path": str(self.sidecar_path),
            "start_frame": self.start_frame,
            "assignments": self.assignments,
            "shinai_pad": self.shinai_pad,
            "headspace_curve": [
                (int(f), float(v)) for f, v in self.headspace_curve_pts
            ],
            "margin_pct": self.margin_pct,
            "segments": self.segments,
            "removed_bows": sorted(self.removed_bows),
            "manual_boxes": {
                int(k): {s: [float(x) for x in v] for s, v in slots.items()}
                for k, slots in self.manual_boxes.items()
            },
        }
        with self.edit_path.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        self.status.showMessage(f"saved {self.edit_path.name}", 3000)

    def _load_edits(self) -> None:
        try:
            with self.edit_path.open("rb") as f:
                payload = pickle.load(f)
        except Exception as e:
            QMessageBox.warning(self, "load error", str(e))
            return
        loaded = payload.get("assignments", [])
        if len(loaded) == len(self.assignments):
            self.assignments = loaded
        if "shinai_pad" in payload:
            self.shinai_pad = float(payload["shinai_pad"])
        if "headspace_curve" in payload:
            self.headspace_curve_pts = [
                (int(f), float(v)) for f, v in payload["headspace_curve"]
            ]
        elif "headspace" in payload:
            # Migrate old single-value headspace to a single curve point at 0.
            v = float(payload["headspace"])
            self.headspace_curve_pts = [(0, v)] if v != HEADSPACE_FACTOR else []
        if "margin_pct" in payload:
            self.margin_pct = float(payload["margin_pct"])
        if "segments" in payload:
            self.segments = [tuple(s) for s in payload["segments"]]
        if "removed_bows" in payload:
            self.removed_bows = {int(f) for f in payload["removed_bows"]}
        if "manual_boxes" in payload:
            self.manual_boxes = {
                int(k): {s: [float(x) for x in v] for s, v in slots.items()}
                for k, slots in payload["manual_boxes"].items()
            }

    # ---------- keyboard ----------

    def keyPressEvent(self, e: QKeyEvent) -> None:
        if not self.frames:
            super().keyPressEvent(e)
            return
        k = e.key()
        if k == Qt.Key.Key_Q:
            self.btn_assign_a.setChecked(not self.btn_assign_a.isChecked())
        elif k == Qt.Key.Key_W:
            self.btn_assign_b.setChecked(not self.btn_assign_b.isChecked())
        elif k == Qt.Key.Key_E:
            self.btn_clear.setChecked(not self.btn_clear.isChecked())
        elif k == Qt.Key.Key_Comma:
            shift = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._step(-self._step_seconds() if shift else -1)
        elif k == Qt.Key.Key_Period:
            shift = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._step(self._step_seconds() if shift else +1)
        elif k == Qt.Key.Key_N:
            self._jump_next_unassigned()
        elif k == Qt.Key.Key_B:
            self._jump_next_bow()
        elif k == Qt.Key.Key_G:
            self._jump_end_of_run()
        elif k == Qt.Key.Key_BracketLeft:
            self._mark_match_start()
        elif k == Qt.Key.Key_BracketRight:
            self._mark_match_end()
        elif k == Qt.Key.Key_O and (e.modifiers() & Qt.KeyboardModifier.ControlModifier):
            self.open_video_dialog()
        elif k == Qt.Key.Key_S and (e.modifiers() & Qt.KeyboardModifier.ControlModifier):
            self._save_edits()
        elif k == Qt.Key.Key_Z and (e.modifiers() & Qt.KeyboardModifier.ControlModifier):
            self._undo()
        elif k == Qt.Key.Key_Space:
            self._toggle_play()
        elif k == Qt.Key.Key_Escape:
            self._stop_play()
            self._set_mode(None)
        else:
            super().keyPressEvent(e)


def _run_detect_standalone(video: Path, sidecar: Path) -> bool:
    """Open the DetectDialog without an EditWindow parent and run detect.py.
    Returns True if detection succeeded (sidecar now exists)."""
    dlg = DetectDialog(None)
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return False
    v = dlg.values()
    args = [
        "detect.py",
        str(video),
        "--model", v["model"],
        "--imgsz", str(v["imgsz"]),
        "--conf", f"{v['conf']:.2f}",
        "--out", str(sidecar),
    ]
    if v["detect_shinai"]:
        args += ["--detect-shinai",
                 "--shinai-conf", f"{v['shinai_conf']:.2f}"]
    log = ProcessLogDialog("Running detect.py…", None)
    proc = QProcess()
    proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)

    def _on_out():
        log.append(bytes(proc.readAllStandardOutput()).decode(
            "utf-8", errors="replace"))

    def _on_done(code: int, _status):
        log.finish(code)

    proc.readyReadStandardOutput.connect(_on_out)
    proc.finished.connect(_on_done)
    log.append(f"$ {sys.executable} " + " ".join(args) + "\n")
    proc.start(sys.executable, args)
    log.exec()
    if proc.state() != QProcess.ProcessState.NotRunning:
        proc.kill()
        proc.waitForFinished(2000)
    return sidecar.exists() and log.exit_code() == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path, nargs="?",
                    help="path to source video (optional — File → Open "
                         "Video… inside the editor if omitted)")
    ap.add_argument("sidecar", type=Path, nargs="?",
                    help="path to detection .pkl "
                         "(auto-derived from video if omitted)")
    args = ap.parse_args()

    app = QApplication(sys.argv)

    win = EditWindow()
    win.show()

    if args.video is not None:
        video = args.video.expanduser().resolve()
        sidecar = args.sidecar
        if sidecar is None:
            sidecar = video.with_suffix(".det.pkl")
        sidecar = Path(sidecar).expanduser().resolve()
        if not sidecar.exists():
            ans = QMessageBox.question(
                win, "No detection sidecar",
                f"No detection sidecar found at\n{sidecar}\n\n"
                "Run detection now?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No)
            if ans == QMessageBox.StandardButton.Yes:
                if _run_detect_standalone(video, sidecar):
                    win.load_session(video, sidecar)
        else:
            win.load_session(video, sidecar)
    else:
        # Trigger the file dialog right after the window is shown — gives
        # the "regular program" experience: window first, then file picker.
        QTimer.singleShot(150, win.open_video_dialog)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
