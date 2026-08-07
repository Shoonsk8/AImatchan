"""
Pass 3 of AutoTrack: read VIDEO + SIDECAR + EDIT, compute a smoothed
crop window per frame, and render a target-resolution MP4 that follows
the two fighters. Audio is muxed back from the source via ffmpeg.

Usage:
    python render.py VIDEO SIDECAR EDIT [--out PATH]
                                        [--width 1920] [--height 1080]
                                        [--smooth 30]   # frames of moving avg
                                        [--limit-sec 240]  # cap per segment
"""
from __future__ import annotations

import argparse
import pickle
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d
from tqdm import tqdm

from core import crop_for_pair, SHINAI_PAD_FACTOR, HEADSPACE_FACTOR, MARGIN_X


def _eval_curve(pts: list[tuple[int, float]], frame: int,
                default: float) -> float:
    if not pts:
        return default
    if frame <= pts[0][0]:
        return pts[0][1]
    if frame >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]; x1, y1 = pts[i + 1]
        if x0 <= frame <= x1:
            if x1 == x0:
                return y0
            t = (frame - x0) / (x1 - x0)
            return y0 + (y1 - y0) * t
    return pts[-1][1]


def _resolve_slot(frames: list[dict], assignments: list[dict],
                  slot: str, frame_w: int,
                  manual_boxes: dict | None = None) -> tuple[list, list]:
    """For each frame, return (box, kpts) for `slot`.
    Priority: real assignment > manual phantom > bracket interpolation
    > forward/backward stake-at-edge > nothing.
    """
    n = len(frames)
    boxes: list = [None] * n
    kpts: list = [None] * n
    for i, asg in enumerate(assignments):
        a = asg.get(slot)
        if a is not None:
            fb = frames[i]["boxes"]
            fk = frames[i]["kpts"]
            if a < len(fb):
                boxes[i] = fb[a]
                kpts[i] = fk[a]
    # Manual phantoms override no-assignment frames; we mark them so they
    # don't get bracketed/staked over.
    is_manual = [False] * n
    if manual_boxes:
        for k, slots in manual_boxes.items():
            i = int(k)
            if 0 <= i < n and slot in slots and boxes[i] is None:
                boxes[i] = np.asarray(slots[slot], dtype=np.float32)
                kpts[i] = np.zeros((17, 3), dtype=np.float32)
                is_manual[i] = True

    # last/next index of *real or manual* boxes for fill logic
    last_idx: list = [None] * n
    last = None
    for i in range(n):
        if boxes[i] is not None:
            last = i
        last_idx[i] = last
    next_idx: list = [None] * n
    nxt = None
    for i in range(n - 1, -1, -1):
        if boxes[i] is not None:
            nxt = i
        next_idx[i] = nxt
    for i in range(n):
        if boxes[i] is None:
            p = last_idx[i]; q = next_idx[i]
            if p is not None and q is not None:
                t = (i - p) / (q - p)
                boxes[i] = (boxes[p] * (1 - t) + boxes[q] * t).astype(np.float32)
                kpts[i] = (kpts[p] * (1 - t) + kpts[q] * t).astype(np.float32)
            elif p is not None:
                boxes[i] = boxes[p].astype(np.float32).copy()
                kpts[i] = kpts[p].astype(np.float32).copy()
            elif q is not None:
                boxes[i] = boxes[q].astype(np.float32).copy()
                kpts[i] = kpts[q].astype(np.float32).copy()
    return boxes, kpts


def compute_raw_crops(frames: list[dict], assignments: list[dict],
                      frame_w: int, frame_h: int, aspect: float,
                      shinai_pad: float,
                      headspace_curve: list[tuple[int, float]],
                      margin_pct: float,
                      manual_boxes: dict | None = None) -> np.ndarray:
    """Returns (N, 4) array of (x,y,w,h) crop rects.
    Frames with no assignments get NaN, filled later."""
    out = np.full((len(frames), 4), np.nan, dtype=np.float32)
    boxes_a, kpts_a = _resolve_slot(frames, assignments, "A", frame_w,
                                    manual_boxes)
    boxes_b, kpts_b = _resolve_slot(frames, assignments, "B", frame_w,
                                    manual_boxes)
    for i in range(len(frames)):
        rect = crop_for_pair(
            boxes_a[i], boxes_b[i], kpts_a[i], kpts_b[i],
            frame_w, frame_h, aspect,
            shinai_pad=shinai_pad,
            headspace=_eval_curve(headspace_curve, i, HEADSPACE_FACTOR),
            margin_x=margin_pct,
            margin_y_top=margin_pct,
            margin_y_bot=margin_pct * 0.3,
            shinai_boxes=frames[i].get("shinai_boxes"),
            shinai_confs=frames[i].get("shinai_confs"),
        )
        if rect is not None:
            out[i] = rect
    return out


def fill_missing(crops: np.ndarray) -> np.ndarray:
    """Forward+backward fill NaN rows from nearest valid neighbours."""
    out = crops.copy()
    n = len(out)
    valid = ~np.isnan(out[:, 0])
    if not valid.any():
        raise SystemExit("no frames have assignments — nothing to render")
    # forward fill
    last = None
    for i in range(n):
        if valid[i]:
            last = out[i].copy()
        elif last is not None:
            out[i] = last
    # backward fill any leading NaN
    nxt = None
    for i in range(n - 1, -1, -1):
        if valid[i]:
            nxt = out[i].copy()
        elif nxt is not None and np.isnan(out[i, 0]):
            out[i] = nxt
    return out


def smooth(crops: np.ndarray, window: int) -> np.ndarray:
    """Symmetric moving average per channel — no lag."""
    if window <= 1:
        return crops
    out = np.empty_like(crops)
    for c in range(crops.shape[1]):
        out[:, c] = uniform_filter1d(crops[:, c], size=window, mode="nearest")
    return out


def clamp_and_int(crops: np.ndarray, frame_w: int, frame_h: int,
                  aspect: float) -> np.ndarray:
    """Clamp each rect to frame bounds while preserving aspect ratio."""
    out = np.empty_like(crops, dtype=np.int32)
    for i, (x, y, w, h) in enumerate(crops):
        # Re-enforce aspect (smoothing can tilt it slightly)
        if w / max(h, 1) > aspect:
            new_w = h * aspect
            cx = x + w / 2
            x = cx - new_w / 2
            w = new_w
        else:
            new_h = w / aspect
            cy = y + h / 2
            y = cy - new_h / 2
            h = new_h
        # Clamp
        if w > frame_w:
            scale = frame_w / w; w *= scale; h *= scale
        if h > frame_h:
            scale = frame_h / h; w *= scale; h *= scale
        x = max(0.0, min(frame_w - w, x))
        y = max(0.0, min(frame_h - h, y))
        out[i] = (int(x), int(y), int(w), int(h))
    return out


def _draw_dashed_rect(img: np.ndarray, pt1: tuple[int, int],
                      pt2: tuple[int, int],
                      color: tuple[int, int, int], thickness: int,
                      dash: int = 14) -> None:
    x1, y1 = pt1; x2, y2 = pt2
    for x in range(x1, x2, dash * 2):
        x_end = min(x + dash, x2)
        cv2.line(img, (x, y1), (x_end, y1), color, thickness)
        cv2.line(img, (x, y2), (x_end, y2), color, thickness)
    for y in range(y1, y2, dash * 2):
        y_end = min(y + dash, y2)
        cv2.line(img, (x1, y), (x1, y_end), color, thickness)
        cv2.line(img, (x2, y), (x2, y_end), color, thickness)


def _draw_box_overlay_on_output(out_img: np.ndarray,
                                box_src: np.ndarray,
                                crop_xywh: tuple[int, int, int, int],
                                target_w: int, target_h: int,
                                is_real: bool,
                                color: tuple[int, int, int],
                                label: str) -> None:
    """Map a source-frame box into the output image's coordinate space and
    draw it there. The output image is the post-crop, post-resize frame, so
    line widths are picked relative to the OUTPUT size — boxes are always
    visible regardless of source resolution / crop tightness."""
    cx, cy, cw, ch = crop_xywh
    if cw <= 0 or ch <= 0:
        return
    sx = target_w / cw
    sy = target_h / ch
    x1 = int(round((box_src[0] - cx) * sx))
    y1 = int(round((box_src[1] - cy) * sy))
    x2 = int(round((box_src[2] - cx) * sx))
    y2 = int(round((box_src[3] - cy) * sy))
    # Clamp to output bounds so partial boxes (mostly off-screen) still draw
    # as whatever sliver remains visible.
    x1c = max(0, min(target_w - 1, x1))
    y1c = max(0, min(target_h - 1, y1))
    x2c = max(0, min(target_w - 1, x2))
    y2c = max(0, min(target_h - 1, y2))
    if x2c <= x1c or y2c <= y1c:
        return
    th_real = max(3, target_w // 240)   # ≈8 in 1080p, ≈4 in 480p
    th_phant = max(2, target_w // 360)
    dash_len = max(8, target_w // 90)
    fscale = max(0.6, target_w / 1280.0)
    fth = max(1, target_w // 700)
    if is_real:
        cv2.rectangle(out_img, (x1c, y1c), (x2c, y2c), color, th_real)
    else:
        _draw_dashed_rect(out_img, (x1c, y1c), (x2c, y2c), color,
                          th_phant, dash=dash_len)
    text = label if is_real else label + "?"
    (tw, ht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fscale, fth)
    pad = max(4, target_w // 250)
    ty = y1c - pad
    if ty - ht - pad < 0:
        ty = y1c + ht + pad
        bg_y1 = ty - ht - pad
        bg_y2 = ty + pad
    else:
        bg_y1 = ty - ht - pad
        bg_y2 = ty + pad
    bg_x2 = min(target_w, x1c + tw + 2 * pad)
    cv2.rectangle(out_img, (x1c, max(0, bg_y1)), (bg_x2, bg_y2),
                  (0, 0, 0), -1)
    cv2.putText(out_img, text, (x1c + pad, ty),
                cv2.FONT_HERSHEY_SIMPLEX, fscale, color, fth)


def _render_segment(video_path: Path, cap: cv2.VideoCapture,
                    crops: np.ndarray, seg_start: int, seg_end: int,
                    sidecar_start_frame: int, fps: float,
                    target_w: int, target_h: int,
                    out_path: Path, label: str,
                    overlay_boxes: bool = False,
                    boxes_a: list | None = None,
                    boxes_b: list | None = None,
                    assignments: list[dict] | None = None) -> None:
    """Render frames [seg_start, seg_end] (inclusive) to out_path.
    crops is indexed in the same domain as seg_start/seg_end (relative
    to the sidecar). cap is reused; we seek inside."""
    abs_first = sidecar_start_frame + seg_start
    cap.set(cv2.CAP_PROP_POS_FRAMES, abs_first)

    tmp_dir = Path(tempfile.mkdtemp(prefix="autotrack_"))
    silent_path = tmp_dir / "video_only.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(silent_path), fourcc, fps,
                             (target_w, target_h))
    if not writer.isOpened():
        raise SystemExit(f"could not open writer for {silent_path}")

    n = seg_end - seg_start + 1
    print(f"  {label}: rendering {n} frames @ {target_w}x{target_h}"
          + ("  (with A/B overlay)" if overlay_boxes else ""))
    for i in tqdm(range(n), unit="f"):
        ok, frame = cap.read()
        if not ok:
            break
        x, y, w, h = crops[seg_start + i]
        if w <= 0 or h <= 0:
            cropped = frame
            crop_xywh = (0, 0, frame.shape[1], frame.shape[0])
        else:
            cropped = frame[y:y+h, x:x+w]
            crop_xywh = (int(x), int(y), int(w), int(h))
        out = cv2.resize(cropped, (target_w, target_h),
                         interpolation=cv2.INTER_AREA)
        if overlay_boxes and boxes_a is not None and boxes_b is not None \
                and assignments is not None:
            fi = seg_start + i
            ba = boxes_a[fi]; bb = boxes_b[fi]
            asg = assignments[fi]
            if ba is not None:
                _draw_box_overlay_on_output(
                    out, ba, crop_xywh, target_w, target_h,
                    asg.get("A") is not None, (50, 50, 255), "A")
            if bb is not None:
                _draw_box_overlay_on_output(
                    out, bb, crop_xywh, target_w, target_h,
                    asg.get("B") is not None, (255, 120, 50), "B")
        writer.write(out)
    writer.release()

    start_sec = abs_first / fps
    duration_sec = n / fps
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(silent_path),
        "-ss", f"{start_sec:.6f}", "-t", f"{duration_sec:.6f}",
        "-i", str(video_path),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("ffmpeg failed; keeping silent video at:", silent_path)
        print(res.stderr)
        shutil.copy(silent_path, out_path)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"  wrote {out_path} ({out_path.stat().st_size/1e6:.1f} MB)")


def _smooth_segment(raw: np.ndarray, seg_start: int, seg_end: int,
                    smooth_window: int, frame_w: int, frame_h: int,
                    aspect: float) -> np.ndarray:
    """Fill+smooth+clamp crops within a single [start,end] inclusive
    segment. Returns full-length array with this segment's slice
    populated and other indices left at 0 (unused)."""
    out_full = np.zeros((len(raw), 4), dtype=np.int32)
    seg = raw[seg_start:seg_end + 1].copy()
    if np.isnan(seg[:, 0]).all():
        # No assignments anywhere in segment — render uncropped (full frame).
        seg = np.tile(np.array([0, 0, frame_w, frame_h], dtype=np.float32),
                      (len(seg), 1))
    else:
        seg = fill_missing(seg)
    seg = smooth(seg, smooth_window)
    seg = clamp_and_int(seg, frame_w, frame_h, aspect)
    out_full[seg_start:seg_end + 1] = seg
    return out_full


def render(video_path: Path, sidecar_path: Path, edit_path: Path,
           out_path: Path, target_w: int, target_h: int,
           smooth_window: int, overlay_boxes: bool = False,
           limit_sec: float | None = None) -> None:
    with sidecar_path.open("rb") as f:
        sidecar = pickle.load(f)
    with edit_path.open("rb") as f:
        edit = pickle.load(f)

    frames = sidecar["frames"]
    assignments = edit["assignments"]
    if len(frames) != len(assignments):
        raise SystemExit("sidecar/edit length mismatch")

    frame_w = sidecar["width"]
    frame_h = sidecar["height"]
    fps = sidecar["fps"]
    start_frame = sidecar["start_frame"]
    aspect = target_w / target_h

    shinai_pad = float(edit.get("shinai_pad", SHINAI_PAD_FACTOR))
    if "headspace_curve" in edit:
        headspace_curve = sorted(
            [(int(f), float(v)) for f, v in edit["headspace_curve"]],
            key=lambda p: p[0],
        )
    elif "headspace" in edit:
        headspace_curve = [(0, float(edit["headspace"]))]
    else:
        headspace_curve = []
    margin_pct = float(edit.get("margin_pct", MARGIN_X))
    segments_raw = edit.get("segments", [])
    raw_manual = edit.get("manual_boxes", {})
    manual_boxes = {
        int(k): {s: list(v) for s, v in slots.items()}
        for k, slots in (raw_manual or {}).items()
    }
    n_manual = sum(len(s) for s in manual_boxes.values())
    print(f"crop params: shinai_pad={shinai_pad:.2f}, "
          f"headspace_curve={len(headspace_curve)} pts, "
          f"margin={margin_pct:.2f}, manual_phantoms={n_manual}")
    print(f"segments: {len(segments_raw)} configured")

    print("computing crops...")
    raw = compute_raw_crops(frames, assignments, frame_w, frame_h,
                            aspect, shinai_pad, headspace_curve, margin_pct,
                            manual_boxes=manual_boxes)
    boxes_a, _kpa = _resolve_slot(frames, assignments, "A", frame_w,
                                  manual_boxes) \
        if overlay_boxes else (None, None)
    boxes_b, _kpb = _resolve_slot(frames, assignments, "B", frame_w,
                                  manual_boxes) \
        if overlay_boxes else (None, None)
    if overlay_boxes:
        n_a = sum(1 for x in boxes_a if x is not None)
        n_b = sum(1 for x in boxes_b if x is not None)
        n_real_a = sum(1 for asg in assignments if asg.get("A") is not None)
        n_real_b = sum(1 for asg in assignments if asg.get("B") is not None)
        print(f"overlay: A drawn on {n_a}/{len(frames)} frames "
              f"({n_real_a} real, {n_a - n_real_a} interpolated); "
              f"B drawn on {n_b}/{len(frames)} frames "
              f"({n_real_b} real, {n_b - n_real_b} interpolated)")
        if n_a == 0 and n_b == 0:
            print("WARNING: no assignments anywhere in this edit.pkl — "
                  "overlay will be invisible because there is nothing to draw")
    n_assigned = int((~np.isnan(raw[:, 0])).sum())
    print(f"  {n_assigned}/{len(raw)} frames have direct crop")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"could not open {video_path}")

    if not segments_raw:
        # No segments: render whole sidecar range as one file.
        segments = [(0, len(raw) - 1)]
    else:
        segments = [(int(s), int(e)) for s, e in segments_raw]

    if limit_sec:
        max_frames = max(1, int(round(limit_sec * fps)))
        capped = []
        n_cut = 0
        for s, e in segments:
            if e - s + 1 > max_frames:
                e = s + max_frames - 1
                n_cut += 1
            capped.append((s, e))
        segments = capped
        print(f"duration limit: {limit_sec:g}s ({max_frames} frames) per "
              f"segment — {n_cut}/{len(segments)} truncated")

    print(f"rendering {len(segments)} segment(s)...")
    for i, (s, e) in enumerate(segments):
        if len(segments) == 1 and not segments_raw:
            seg_out = out_path
        else:
            seg_out = out_path.with_name(
                f"{out_path.stem}.match{i+1:02d}{out_path.suffix}")
        crops = _smooth_segment(raw, s, e, smooth_window,
                                frame_w, frame_h, aspect)
        _render_segment(video_path, cap, crops, s, e, start_frame, fps,
                        target_w, target_h, seg_out,
                        label=f"match {i+1}/{len(segments)}",
                        overlay_boxes=overlay_boxes,
                        boxes_a=boxes_a, boxes_b=boxes_b,
                        assignments=assignments)

    cap.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("sidecar", type=Path)
    ap.add_argument("edit", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--smooth", type=int, default=30,
                    help="moving-average window in frames (0 to disable)")
    ap.add_argument("--limit-sec", type=float, default=None,
                    help="cap each rendered segment to this many seconds "
                         "(e.g. 180 YouTube Short, 240 Suno hook)")
    ap.add_argument("--overlay-boxes", action="store_true",
                    help="draw the A/B fighter boxes on the rendered output "
                         "(real assignments solid, interpolated dashed)")
    args = ap.parse_args()
    if args.out is None:
        args.out = args.edit.with_suffix(".out.mp4")
    render(args.video, args.sidecar, args.edit, args.out,
           args.width, args.height, args.smooth,
           overlay_boxes=args.overlay_boxes,
           limit_sec=args.limit_sec)


if __name__ == "__main__":
    main()
