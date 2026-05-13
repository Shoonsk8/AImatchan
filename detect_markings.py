"""
Optional pass: classical-CV detection of shinai white markings (kissaki
tip cap + nakayui wrap). Adds a `markings` field to each frame in the
sidecar — list of (x, y, area) tuples in original frame coords. The
editor draws these as small yellow dots so you can judge how often they
land on real shinai markings vs. floor lines / banners / stray whites.

Usage:
    python detect_markings.py VIDEO SIDECAR
        [--v-min 200] [--s-max 60]
        [--min-area 10] [--max-area 400]
        [--max-aspect 4]

The defaults are tuned for 4K kendo footage in a typical gym. Lower
--v-min to be more permissive (more whites), raise --s-max to admit
slightly tinted whites, etc.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def find_markings(frame_bgr: np.ndarray,
                  v_min: int = 200, s_max: int = 60,
                  min_area: int = 10, max_area: int = 400,
                  max_aspect: float = 4.0,
                  ) -> list[tuple[float, float, float]]:
    """Return [(x, y, area), …] for compact white blobs in the frame."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 2] >= v_min) & (hsv[:, :, 1] <= s_max))
    mask = mask.astype(np.uint8) * 255
    n, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8)
    out: list[tuple[float, float, float]] = []
    for i in range(1, n):  # 0 is background
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area or area > max_area:
            continue
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        if max(w, h) > max_aspect * max(1, min(w, h)):
            continue  # too elongated (lines, banners' edges)
        cx, cy = centroids[i]
        out.append((float(cx), float(cy), float(area)))
    return out


def run(video_path: Path, sidecar_path: Path, v_min: int, s_max: int,
        min_area: int, max_area: int, max_aspect: float) -> None:
    with sidecar_path.open("rb") as f:
        sidecar = pickle.load(f)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"could not open {video_path}")

    start_frame = sidecar["start_frame"]
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frames = sidecar["frames"]
    n_total = 0
    for fdata in tqdm(frames, unit="f"):
        ok, frame = cap.read()
        if not ok:
            break
        m = find_markings(frame, v_min, s_max, min_area, max_area, max_aspect)
        fdata["markings"] = m
        n_total += len(m)
    cap.release()

    sidecar["markings_params"] = {
        "v_min": v_min, "s_max": s_max,
        "min_area": min_area, "max_area": max_area,
        "max_aspect": max_aspect,
    }
    with sidecar_path.open("wb") as f:
        pickle.dump(sidecar, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"\nfound {n_total} markings across {len(frames)} frames "
          f"(avg {n_total/max(1, len(frames)):.1f} per frame)")
    print(f"saved sidecar: {sidecar_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("sidecar", type=Path)
    ap.add_argument("--v-min", type=int, default=200,
                    help="minimum HSV V channel for 'white' (0..255)")
    ap.add_argument("--s-max", type=int, default=60,
                    help="maximum HSV S channel for 'white' (0..255)")
    ap.add_argument("--min-area", type=int, default=10)
    ap.add_argument("--max-area", type=int, default=400)
    ap.add_argument("--max-aspect", type=float, default=4.0,
                    help="reject blobs longer than max_aspect × shorter side")
    args = ap.parse_args()
    run(args.video, args.sidecar, args.v_min, args.s_max,
        args.min_area, args.max_area, args.max_aspect)


if __name__ == "__main__":
    main()
