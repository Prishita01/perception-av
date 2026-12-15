"""Connection helper for the local warehouse database.

Uses LAYERS_DB_* variables on purpose, so a .env that points DB_HOST at RDS
can never redirect these scripts to the cloud database.
"""
import os
import pathlib

import psycopg2

REPO = pathlib.Path(__file__).resolve().parents[2]
SNAPSHOT = REPO / "snapshot"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "warehouse-db"}


def connect():
    host = os.getenv("LAYERS_DB_HOST", "localhost")
    if host not in LOCAL_HOSTS:
        raise SystemExit(f"refusing to use non-local database host: {host}")
    return psycopg2.connect(
        host=host,
        port=os.getenv("LAYERS_DB_PORT", "5433"),
        dbname=os.getenv("LAYERS_DB_NAME", "perception"),
        user=os.getenv("LAYERS_DB_USER", "perception"),
        password=os.getenv("LAYERS_DB_PASSWORD", "perception"),
    )


def reset(conn):
    """Recreate the four pipeline tables empty, using the project's own schema file."""
    with conn.cursor() as cur:
        cur.execute(
            "DROP TABLE IF EXISTS retraining_queue, masks, detections, frames CASCADE"
        )
        cur.execute((REPO / "scripts" / "schema.sql").read_text())
    conn.commit()
