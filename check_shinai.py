import pickle
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "4K3_7509.det.pkl")
with path.open("rb") as f:
    d = pickle.load(f)

print("sidecar:", path)
print("shinai_model:", d.get("shinai_model"))
print("shinai_conf threshold used:", d.get("shinai_conf"))

n_total = len(d["frames"])
n_with_shinai = sum(
    1 for f in d["frames"]
    if "shinai_boxes" in f and len(f["shinai_boxes"]) > 0
)
n_total_dets = sum(
    len(f.get("shinai_boxes", []))
    for f in d["frames"]
)

print(f"frames with at least one shinai box: {n_with_shinai}/{n_total}")
print(f"total shinai detections across all frames: {n_total_dets}")

if n_total_dets > 0:
    confs = [
        float(c)
        for f in d["frames"]
        for c in f.get("shinai_confs", [])
    ]
    confs.sort()
    print(f"conf range: min={confs[0]:.3f}, "
          f"median={confs[len(confs)//2]:.3f}, "
          f"max={confs[-1]:.3f}")

    # Print top 10 highest-confidence detections so the user can scrub
    # there in the editor and verify yellow boxes render.
    hits = []
    for f in d["frames"]:
        for c in f.get("shinai_confs", []):
            hits.append((float(c), f["frame_idx"]))
    hits.sort(reverse=True)
    print("\ntop hits (frame_idx, conf) — scrub to these to see yellow:")
    for c, fi in hits[:10]:
        print(f"  frame {fi}  conf {c:.3f}")
