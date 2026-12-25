"""Run the authors' FastSAM3D on one camera bag of the open Kimera-Multi subset; store JSON."""
import argparse
import json
import os
import time

import cv2
import numpy as np
from pathlib import Path
from rosbags.highlevel import AnyReader

from tcaff.fastsam3D.fastsam3D import FastSAM3D


def stamp(msg):
    """Header time in seconds."""
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def main():
    """Sample the bag at --rate and write time, detections (camera frame), widths, heights."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--robot", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--rate", type=float, default=10.0)
    ap.add_argument("--max-frames", type=int, default=10**9)
    ap.add_argument("--window", type=float, nargs=2, default=[0.0, np.inf],
                    help="seconds after the first image to use")
    args = ap.parse_args()
    seg = FastSAM3D(os.path.join(args.data, "FastSAM-x.pt"), imgsz=args.imgsz, device="cpu")
    base = f"/{args.robot}/forward"
    color_topic, depth_topic = f"{base}/color/image_raw/compressed", f"{base}/depth/image_rect_raw"
    items, depth, K, next_t, info = [], None, None, -np.inf, {}
    sec, t_first = [], None
    with AnyReader([Path(args.data) / f"{args.robot}_camera.bag"]) as bag:
        for c in bag.connections:
            print(f"[kimera] {c.topic} {c.msgtype} {c.msgcount}", flush=True)
        for c, _, raw in bag.messages():
            if c.topic.endswith("camera_info"):
                if c.topic not in info:
                    msg = bag.deserialize(raw, c.msgtype)
                    info[c.topic] = np.array(getattr(msg, "K", getattr(msg, "k", None))).reshape(3, 3)
                    print(f"[kimera] {c.topic} {msg.width}x{msg.height} {info[c.topic].tolist()}")
                    if "/color/" in c.topic:
                        K = info[c.topic]
                continue
            if c.topic == depth_topic:
                depth = bag.deserialize(raw, c.msgtype)
                continue
            if c.topic != color_topic or depth is None or K is None:
                continue
            msg = bag.deserialize(raw, c.msgtype)
            t = stamp(msg)
            t_first = t if t_first is None else t_first
            if t - t_first > args.window[1]:
                break
            if t - t_first < args.window[0]:
                continue
            if t < next_t or abs(t - stamp(depth)) > 0.1:
                continue
            next_t = max(next_t + 1 / args.rate, t + 0.5 / args.rate)
            img = cv2.imdecode(np.asarray(msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
            dep = np.frombuffer(depth.data.tobytes(), np.uint16).reshape(depth.height, depth.width)
            if dep.shape != img.shape[:2]:
                raise SystemExit(f"depth {dep.shape} and colour {img.shape} differ")
            tic = time.perf_counter()
            meas = seg.run(img, dep, K)
            sec.append(time.perf_counter() - tic)
            items.append({"time": t, "detections": meas["detections"],
                          "widths": [float(w) for w in meas["widths"]],
                          "heights": [float(h) for h in meas["heights"]]})
            if len(items) >= args.max_frames:
                break
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(items, fh)
    n = [len(i["detections"]) for i in items]
    print(f"[kimera] {args.robot}: {len(items)} frames, {np.mean(n):.1f} segments per frame, "
          f"{np.mean(sec):.2f} s per frame")


if __name__ == "__main__":
    main()
