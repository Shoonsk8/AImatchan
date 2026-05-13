"""
Pass 1 of AutoTrack: run YOLO-pose on every frame of a video and save all
person detections (bbox + keypoints) to a sidecar .pkl next to the video.

Usage:
    python detect.py VIDEO [--start SEC] [--duration SEC]
                          [--model yolov8s-pose.pt] [--imgsz 1280]
                          [--conf 0.25] [--out PATH]
                          [--detect-shinai] [--shinai-model yolov8s.pt]
                          [--shinai-conf 0.10]

The optional --detect-shinai pass runs a SECOND general detector and saves
COCO class 39 (baseball bat) boxes per frame as a proxy for shinai. Slow,
experimental — useful for evaluating whether bat-class detection picks up
kendo bamboo swords before investing in a custom-trained model.
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO


def run(video_path: Path, start: float, duration: float | None,
        model_name: str, imgsz: int, conf: float, out_path: Path,
        detect_shinai: bool = False, shinai_model_name: str = "yolov8s.pt",
        shinai_conf: float = 0.10) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"could not open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = int(round(start * fps))
    if duration is None:
        end_frame = n_total
    else:
        end_frame = min(n_total, start_frame + int(round(duration * fps)))
    n_frames = end_frame - start_frame

    print(f"video: {width}x{height} @ {fps:.2f}fps, {n_total} frames")
    print(f"processing frames {start_frame}..{end_frame} ({n_frames} frames)")
    print(f"model: {model_name}, imgsz={imgsz}, conf={conf}")

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(model_name)
    model.to(device)

    shinai_model = None
    if detect_shinai:
        print(f"shinai pass: model={shinai_model_name}, conf={shinai_conf}, "
              f"COCO class=39 (baseball bat)")
        shinai_model = YOLO(shinai_model_name)
        shinai_model.to(device)

    frames_data: list[dict] = []
    t0 = time.time()
    pbar = tqdm(total=n_frames, unit="f")
    frame_idx = start_frame
    while frame_idx < end_frame:
        ok, frame = cap.read()
        if not ok:
            break

        # Inference at reduced size (model handles letterboxing internally,
        # ultralytics returns coords in the *original* frame's pixel space).
        results = model.predict(
            frame, imgsz=imgsz, conf=conf, classes=[0],
            verbose=False, device=device,
        )
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            boxes = np.zeros((0, 4), dtype=np.float32)
            confs = np.zeros((0,), dtype=np.float32)
            kpts = np.zeros((0, 17, 3), dtype=np.float32)
        else:
            boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32)
            confs = r.boxes.conf.cpu().numpy().astype(np.float32)
            if r.keypoints is not None and r.keypoints.data is not None:
                kpts = r.keypoints.data.cpu().numpy().astype(np.float32)
            else:
                kpts = np.zeros((boxes.shape[0], 17, 3), dtype=np.float32)

        record = {
            "frame_idx": frame_idx,
            "boxes": boxes,
            "confs": confs,
            "kpts": kpts,
        }
        if shinai_model is not None:
            sres = shinai_model.predict(
                frame, imgsz=imgsz, conf=shinai_conf, classes=[39],
                verbose=False, device=device,
            )[0]
            if sres.boxes is None or len(sres.boxes) == 0:
                s_boxes = np.zeros((0, 4), dtype=np.float32)
                s_confs = np.zeros((0,), dtype=np.float32)
            else:
                s_boxes = sres.boxes.xyxy.cpu().numpy().astype(np.float32)
                s_confs = sres.boxes.conf.cpu().numpy().astype(np.float32)
            record["shinai_boxes"] = s_boxes
            record["shinai_confs"] = s_confs
        frames_data.append(record)
        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    elapsed = time.time() - t0

    sidecar = {
        "video_path": str(video_path),
        "width": width, "height": height, "fps": fps,
        "n_total_frames": n_total,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "model": model_name,
        "imgsz": imgsz,
        "conf": conf,
        "shinai_model": shinai_model_name if shinai_model is not None else None,
        "shinai_conf": shinai_conf if shinai_model is not None else None,
        "frames": frames_data,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(sidecar, f, protocol=pickle.HIGHEST_PROTOCOL)

    n_persons_total = sum(len(f["boxes"]) for f in frames_data)
    print(f"\ndone in {elapsed:.1f}s ({n_frames/elapsed:.1f} fps)")
    print(f"detections: {n_persons_total} persons across {n_frames} frames "
          f"({n_persons_total/max(n_frames,1):.1f}/frame avg)")
    print(f"saved sidecar: {out_path}  ({out_path.stat().st_size/1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--model", default="yolov8s-pose.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--detect-shinai", action="store_true",
                    help="add a second detection pass for COCO class 39 "
                         "(baseball bat) as a proxy for shinai")
    ap.add_argument("--shinai-model", default="yolov8s.pt",
                    help="model to use for the shinai pass (general detector)")
    ap.add_argument("--shinai-conf", type=float, default=0.10,
                    help="confidence threshold for the shinai pass")
    args = ap.parse_args()

    # Resolve to absolute so the sidecar lands deterministically next to
    # the source video (or wherever --out points), not relative to CWD.
    args.video = args.video.expanduser().resolve()
    if args.out is None:
        suffix = ""
        if args.start or args.duration is not None:
            d = "all" if args.duration is None else f"{args.duration:g}s"
            suffix = f".s{args.start:g}_{d}"
        args.out = args.video.with_suffix(f"{suffix}.det.pkl")
    args.out = args.out.expanduser().resolve()
    print(f"input video:   {args.video}")
    print(f"output sidecar: {args.out}")

    run(args.video, args.start, args.duration, args.model,
        args.imgsz, args.conf, args.out,
        detect_shinai=args.detect_shinai,
        shinai_model_name=args.shinai_model,
        shinai_conf=args.shinai_conf)


if __name__ == "__main__":
    main()
