"""Write the local warehouse tables to snapshot/*.csv.

scenes.csv is a copy of the dbt seed, so the snapshot can be read on its own.

masks.rle_mask is left out to keep the files small; masks.area is kept.
created_at columns are left out because they only record when the rebuild ran.
"""
import shutil

from db import REPO, SNAPSHOT, connect

TABLES = {
    "frames": ("frame_id, scene_token, timestamp, camera_channel, s3_key", "timestamp"),
    "detections": ("id, frame_id, class_id, class_name, confidence, "
                   "bbox_x_min, bbox_y_min, bbox_x_max, bbox_y_max", "id"),
    "masks": ("id, frame_id, detection_id, class_name, area", "id"),
    "retraining_queue": ("id, frame_id, mining_strategy, priority_score, reason", "id"),
}


def main():
    SNAPSHOT.mkdir(exist_ok=True)
    conn = connect()
    cur = conn.cursor()
    for table, (columns, order) in TABLES.items():
        path = SNAPSHOT / f"{table}.csv"
        with path.open("w", newline="") as f:
            cur.copy_expert(
                f"COPY (SELECT {columns} FROM {table} ORDER BY {order}) "
                "TO STDOUT WITH (FORMAT csv, HEADER)", f)
        print(f"{path.name}: {cur.rowcount} rows, {path.stat().st_size / 1024:.0f} KB")
    conn.close()
    shutil.copyfile(REPO / "dbt" / "seeds" / "nuscenes_scenes.csv", SNAPSHOT / "scenes.csv")


if __name__ == "__main__":
    main()
