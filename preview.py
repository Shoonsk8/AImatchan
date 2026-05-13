"""
Render a preview video that overlays the detections from a sidecar onto
the source video, so we can eyeball detection quality.

Usage:
    python preview.py VIDEO SIDECAR [--out PATH] [--scale 0.5]
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


# COCO-17 skeleton edges (pairs of keypoint indices)
SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),         # arms
    (11, 13), (13, 15), (12, 14), (14, 16),  # legs
    (5, 6), (11, 12), (5, 11), (6, 12),      # torso
    (0, 5), (0, 6),                          # head-shoulder
]


def color_for_index(i: int) -> tuple[int, int, int]:
    palette = [
        (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
        (255, 0, 255), (255, 255, 0), (0, 128, 255), (128, 0, 255),
        (255, 128, 0), (128, 255, 0), (255, 0, 128), (0, 255, 128),
    ]
    return palette[i % len(palette)]


def draw(frame: np.ndarray, boxes: np.ndarray, confs: np.ndarray,
         kpts: np.ndarray,
         shinai_boxes: np.ndarray | None = None,
         shinai_confs: np.ndarray | None = None) -> None:
    for i, (box, conf) in enumerate(zip(boxes, confs)):
        c = color_for_index(i)
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        label = f"{i}:{conf:.2f}"
        cv2.putText(frame, label, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
        if i < len(kpts):
            for a, b in SKELETON:
                pa, pb = kpts[i, a], kpts[i, b]
                if pa[2] > 0.3 and pb[2] > 0.3:
                    cv2.line(frame, (int(pa[0]), int(pa[1])),
                             (int(pb[0]), int(pb[1])), c, 2)
            for kp in kpts[i]:
                if kp[2] > 0.3:
                    cv2.circle(frame, (int(kp[0]), int(kp[1])), 3, c, -1)

    # Shinai pass (COCO class 39 / baseball bat) — bright yellow boxes.
    if shinai_boxes is not None and len(shinai_boxes) > 0:
        for box, conf in zip(shinai_boxes, shinai_confs):
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, f"shinai? {conf:.2f}",
                        (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)


def run(video_path: Path, sidecar_path: Path, out_path: Path,
        scale: float) -> None:
    with sidecar_path.open("rb") as f:
        sidecar = pickle.load(f)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"could not open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_w = int(src_w * scale)
    out_h = int(src_h * scale)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        raise SystemExit(f"could not open writer for {out_path}")

    start_frame = sidecar["start_frame"]
    end_frame = sidecar["end_frame"]
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frames_iter = iter(sidecar["frames"])
    n = end_frame - start_frame
    for _ in tqdm(range(n), unit="f"):
        ok, frame = cap.read()
        if not ok:
            break
        try:
            fdata = next(frames_iter)
        except StopIteration:
            break
        draw(frame, fdata["boxes"], fdata["confs"], fdata["kpts"],
             fdata.get("shinai_boxes"), fdata.get("shinai_confs"))
        if scale != 1.0:
            frame = cv2.resize(frame, (out_w, out_h),
                               interpolation=cv2.INTER_AREA)
        writer.write(frame)

    cap.release()
    writer.release()
    print(f"wrote {out_path} ({out_path.stat().st_size/1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("sidecar", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--scale", type=float, default=0.5)
    args = ap.parse_args()
    if args.out is None:
        args.out = args.sidecar.with_suffix(".preview.mp4")
    run(args.video, args.sidecar, args.out, args.scale)


if __name__ == "__main__":
    main()
