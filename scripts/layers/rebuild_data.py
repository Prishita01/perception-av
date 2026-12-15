"""Rebuild frames, detections, masks and the retraining queue on a laptop.

Runs the project's existing detection, segmentation and mining functions on the
local nuScenes mini images and writes to the local warehouse database only.
Nothing is written to the source folder, S3 or RDS, and monitoring/degrade.py
is not run, so confidences are the raw model outputs.

    python scripts/layers/rebuild_data.py /path/to/project-with-data

The folder must contain data/raw (nuScenes v1.0-mini) and yolo26n.pt.
This replaces the contents of the local warehouse tables.
"""
import argparse
import pathlib
import sys
import time

import numpy as np
import torch
from PIL import Image

REPO = pathlib.Path(__file__).resolve().parents[2]
for folder in ("ingestion", "inference", "monitoring"):
    sys.path.insert(0, str(REPO / folder))

import detect  # noqa: E402
import ingest  # noqa: E402
import miner  # noqa: E402
import segment  # noqa: E402
from db import connect, reset  # noqa: E402


def load_frames(conn, raw):
    """Same rows as ingest.main(), without the S3 upload. Returns s3_key -> image path."""
    nusc = ingest.NuScenes(version="v1.0-mini", dataroot=str(raw), verbose=False)
    paths = {}
    for sample in nusc.sample:
        cam = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
        s3_key = f"frames/{sample['scene_token']}/{cam['token']}.jpg"
        ingest.insert_frame(conn, {
            "frame_id": cam["token"],
            "scene_token": sample["scene_token"],
            "timestamp": cam["timestamp"],
            "camera_channel": "CAM_FRONT",
            "s3_key": s3_key,
        })
        paths[s3_key] = raw / cam["filename"]
    return paths


def run_detections(conn, paths, weights):
    model = detect.YOLO(str(weights))
    for frame_id, s3_key in sorted(detect.pending_frames(conn)):
        found = detect.run_detection(model, str(paths[s3_key]))
        detect.insert_detections(conn, frame_id, found)
    print(f"detection device: {model.device}")


def run_masks(conn, paths):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"segmentation device: {device}")
    predictor = segment.SAM2ImagePredictor.from_pretrained(
        "facebook/sam2-hiera-tiny", device=device
    )
    for n, (frame_id, s3_key) in enumerate(sorted(segment.pending_frames(conn)), 1):
        predictor.set_image(np.array(Image.open(paths[s3_key])))
        for det_id, class_name, _, x1, y1, x2, y2 in segment.frame_detections(conn, frame_id):
            masks, _, _ = predictor.predict(
                box=np.array([x1, y1, x2, y2]), multimask_output=False
            )
            mask = masks[0]
            segment.insert_mask(conn, frame_id, det_id, class_name,
                                segment.to_rle(mask), int(mask.sum()))
        if n % 50 == 0:
            print(f"  {n} frames segmented", flush=True)


def run_miners(conn):
    miner.mine_low_confidence(conn)
    miner.mine_traffic_light_failures(conn)
    miner.mine_dense_scenes(conn)


def timed(label, fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    print(f"{label}: {time.perf_counter() - start:.1f}s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=pathlib.Path)
    source = parser.parse_args().source.resolve()

    raw, weights = source / "data" / "raw", source / "yolo26n.pt"
    for needed in (raw / "v1.0-mini", weights):
        if not needed.exists():
            raise SystemExit(f"not found: {needed}")

    conn = connect()
    reset(conn)
    paths = timed("frames", load_frames, conn, raw)
    timed("detections", run_detections, conn, paths, weights)
    timed("masks", run_masks, conn, paths)
    timed("miners", run_miners, conn)
    conn.close()


if __name__ == "__main__":
    main()
