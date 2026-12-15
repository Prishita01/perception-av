"""Export the rolling_class_confidence model to data/exports/confidence_trends.csv."""
from db import REPO, connect

OUT = REPO / "data" / "exports" / "confidence_trends.csv"

QUERY = """
    SELECT scene_name, is_night::text AS is_night, frame_number,
           to_char(captured_at AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS.MS') AS captured_at_utc,
           frame_id, class_name, detection_count,
           round(mean_confidence::numeric, 4)            AS mean_confidence,
           round(rolling_7_frame_confidence::numeric, 4) AS rolling_7_frame_confidence,
           frames_in_window
    FROM analytics.rolling_class_confidence
    ORDER BY scene_name, class_name, frame_number
"""


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    conn = connect()
    cur = conn.cursor()
    with OUT.open("w", newline="") as f:
        cur.copy_expert(f"COPY ({QUERY}) TO STDOUT WITH (FORMAT csv, HEADER)", f)
    print(f"{OUT.relative_to(REPO)}: {cur.rowcount} rows")
    conn.close()


if __name__ == "__main__":
    main()
