"""Load snapshot/*.csv into the local warehouse database, replacing its tables.

The schema requires masks.rle_mask, which the snapshot does not include, so
that column is filled with a marker string instead of mask data.
"""
from db import SNAPSHOT, connect, reset

RLE_MARKER = "not in snapshot"
TABLES = ("frames", "detections", "masks", "retraining_queue")


def main():
    conn = connect()
    reset(conn)
    cur = conn.cursor()
    cur.execute(f"ALTER TABLE masks ALTER COLUMN rle_mask SET DEFAULT '{RLE_MARKER}'")
    for table in TABLES:
        with (SNAPSHOT / f"{table}.csv").open() as f:
            columns = f.readline().strip()
            cur.copy_expert(f"COPY {table} ({columns}) FROM STDIN WITH (FORMAT csv)", f)
        print(f"{table}: {cur.rowcount} rows")
        if table != "frames":
            cur.execute(f"SELECT setval('{table}_id_seq', (SELECT MAX(id) FROM {table}))")
    conn.commit()
    conn.close()


if __name__ == "__main__":
    main()
