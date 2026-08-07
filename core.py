"""Shared geometry helpers used by aimatchan.py and render.py."""
from __future__ import annotations

import math
import numpy as np

# Default tightness parameters. All overridable per call.
SHINAI_PAD_FACTOR = 0.35   # body-heights above the raised wrist (hand-based)
HEADSPACE_FACTOR = 0.10    # body-heights always added above bbox top
MARGIN_X = 0.03            # fraction of bbox width
MARGIN_Y_TOP = 0.03
MARGIN_Y_BOTTOM = 0.01
IOU_PROPAGATE_MIN = 0.30


def iou(b1: np.ndarray, b2: np.ndarray) -> float:
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def _shinai_near_fighter(sb: np.ndarray, fighter: np.ndarray,
                         body_h: float) -> bool:
    """True if a shinai box is plausibly held by a fighter — horizontal
    overlap (with margin) and within roughly one body-height above the
    fighter's top, but not entirely below the fighter."""
    fx1, fy1, fx2, fy2 = fighter
    sx1, sy1, sx2, sy2 = sb
    margin = body_h * 0.3
    if sx2 < fx1 - margin or sx1 > fx2 + margin:
        return False
    if sy1 > fy2:
        return False
    if sy2 < fy1 - body_h * 1.5:
        return False
    return True


def crop_for_pair(box_a: np.ndarray | None, box_b: np.ndarray | None,
                  kpts_a: np.ndarray | None, kpts_b: np.ndarray | None,
                  frame_w: int, frame_h: int,
                  aspect: float = 16 / 9,
                  shinai_pad: float = SHINAI_PAD_FACTOR,
                  headspace: float = HEADSPACE_FACTOR,
                  margin_x: float = MARGIN_X,
                  margin_y_top: float = MARGIN_Y_TOP,
                  margin_y_bot: float = MARGIN_Y_BOTTOM,
                  shinai_boxes: np.ndarray | None = None,
                  shinai_confs: np.ndarray | None = None,
                  shinai_min_conf: float = 0.20,
                  ) -> tuple[int, int, int, int] | None:
    """Compute a crop rectangle (x,y,w,h) that contains both fighters
    plus any raised shinai. Returns None if neither is assigned."""
    pts_min = []
    pts_max = []
    for box, kp in ((box_a, kpts_a), (box_b, kpts_b)):
        if box is None:
            continue
        x1, y1, x2, y2 = box
        left = x1
        right = x2
        body_h = max(1.0, y2 - y1)
        # Always-on headspace above bbox top — shinai tip can extend high
        # even when wrists are at chest level (e.g. forward-pointing tip).
        top = y1 - body_h * headspace
        if kp is not None and len(kp) >= 11 and shinai_pad > 0:
            head_y = kp[0, 1] if kp[0, 2] > 0.3 else y1
            wrists = [kp[i, 1] for i in (9, 10) if kp[i, 2] > 0.3]
            if wrists:
                wrist_top = min(wrists)
                # Engage shinai-tip padding once the wrists enter the "head
                # zone" (within 25 % body-height below the head, or higher).
                # Pad scales with how high the wrists are: minimal at the
                # bottom of the zone, ~1.5× base at head height, capped at
                # 2.5× well above the head. This way "hand around head
                # height" already gets generous headspace, not just "hand
                # strictly above head".
                zone = body_h * 0.25
                rise = (head_y + zone - wrist_top) / zone
                if rise > 0:
                    eff_pad = shinai_pad * min(2.5, rise * 1.5)
                    top = min(top, wrist_top - body_h * eff_pad)
        # Bat-class detections (shinai): extend top/left/right of THIS
        # fighter's effective bbox to enclose any shinai box plausibly
        # belonging to them. Bottom is not extended (shinai shouldn't pull
        # the crop down past the feet).
        if shinai_boxes is not None and len(shinai_boxes) > 0:
            for i, sb in enumerate(shinai_boxes):
                if shinai_confs is not None and i < len(shinai_confs):
                    if shinai_confs[i] < shinai_min_conf:
                        continue
                if _shinai_near_fighter(sb, np.asarray((x1, y1, x2, y2)),
                                        body_h):
                    top = min(top, float(sb[1]))
                    left = min(left, float(sb[0]))
                    right = max(right, float(sb[2]))
        pts_min.append((left, top))
        pts_max.append((right, y2))
    if not pts_min:
        return None
    x_min = min(p[0] for p in pts_min)
    y_min = min(p[1] for p in pts_min)
    x_max = max(p[0] for p in pts_max)
    y_max = max(p[1] for p in pts_max)

    mx = (x_max - x_min) * margin_x
    my_t = (y_max - y_min) * margin_y_top
    my_b = (y_max - y_min) * margin_y_bot
    x_min -= mx; x_max += mx
    y_min -= my_t; y_max += my_b

    w = x_max - x_min
    h = y_max - y_min
    if w / max(h, 1) < aspect:
        # Subject is taller than the target aspect → widen, keep same height.
        new_w = h * aspect
        cx = (x_min + x_max) / 2
        x_min, x_max = cx - new_w / 2, cx + new_w / 2
    else:
        # Subject is wider than the target aspect → grow height. Anchor the
        # BOTTOM edge at the feet (with the small bottom margin already
        # applied) and add the new height upward — never below the feet.
        new_h = w / aspect
        y_min = y_max - new_h

    x_min = max(0.0, x_min); y_min = max(0.0, y_min)
    x_max = min(float(frame_w), x_max); y_max = min(float(frame_h), y_max)
    return int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)


# ---------- bow detection ----------

def _person_bow_score(kp: np.ndarray, box: np.ndarray) -> float:
    """Returns 0..1 indicating how 'bowed' a person is. 0 = standing
    upright, 1 = fully folded. Uses shoulder-vs-hip geometry from the
    COCO-17 keypoints."""
    # Need both shoulders and both hips visible.
    if any(kp[i, 2] < 0.3 for i in (5, 6, 11, 12)):
        return 0.0
    sx = (kp[5, 0] + kp[6, 0]) / 2
    sy = (kp[5, 1] + kp[6, 1]) / 2
    hx = (kp[11, 0] + kp[12, 0]) / 2
    hy = (kp[11, 1] + kp[12, 1]) / 2
    dx = sx - hx
    dy = sy - hy  # negative when standing (shoulder above hip)
    # Side-on bow: angle from "up" (negative-y direction).
    if dy >= 0:
        # shoulder at or below hip → past vertical, very bowed
        angle = 90.0 + math.degrees(math.atan2(abs(dx), max(dy, 1e-3)))
    else:
        angle = math.degrees(math.atan2(abs(dx), -dy))
    angle_score = min(1.0, angle / 60.0)  # 60° = fully bowed (side view)

    # Front-on bow: torso "compresses" since we lose vertical extent.
    box_h = max(box[3] - box[1], 1.0)
    torso_len = math.hypot(dx, dy)
    compression = torso_len / box_h        # standing ~0.4-0.5
    comp_score = max(0.0, 1.0 - compression / 0.30)  # below 0.30 → bowed

    return max(angle_score, comp_score)


def detect_bows(frames: list[dict], fps: float,
                min_persons: int = 1, score_threshold: float = 0.55,
                min_duration_sec: float = 0.3,
                merge_gap_sec: float = 1.5) -> list[int]:
    """Find frame indices where >= min_persons appear to be bowing
    simultaneously, sustained for min_duration_sec. Returns the
    middle-of-bow frame index for each event (relative index, i.e.
    same domain as edit slider, NOT absolute video frame)."""
    n = len(frames)
    bow_count = np.zeros(n, dtype=np.int32)
    for i, fdata in enumerate(frames):
        boxes = fdata["boxes"]; kpts = fdata["kpts"]
        c = 0
        for kp, box in zip(kpts, boxes):
            if _person_bow_score(kp, box) >= score_threshold:
                c += 1
        bow_count[i] = c

    min_run = max(1, int(round(min_duration_sec * fps)))
    merge_gap = max(1, int(round(merge_gap_sec * fps)))

    runs: list[tuple[int, int]] = []
    in_run = False; rs = 0
    for i in range(n):
        active = bow_count[i] >= min_persons
        if active and not in_run:
            in_run = True; rs = i
        elif not active and in_run:
            if (i - rs) >= min_run:
                runs.append((rs, i - 1))
            in_run = False
    if in_run and (n - rs) >= min_run:
        runs.append((rs, n - 1))

    # Merge runs that are very close together (one bow split by missed frames).
    merged: list[tuple[int, int]] = []
    for s, e in runs:
        if merged and s - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    return [(s + e) // 2 for s, e in merged]
