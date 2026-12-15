"""Compare the local warehouse with the original run, and exit 1 on any difference.

Reference values come from MLflow run 0c9ca5314c994568afe68fb7ec360ad2
(experiment perception-av-baseline). The mask total comes from README.md.
"""
import sys

from db import connect

# class_name: (count, average confidence, minimum confidence)
MLFLOW = {
    "backpack": (5, 0.4333, 0.3302),
    "bicycle": (5, 0.5229, 0.3748),
    "bus": (70, 0.5675, 0.2511),
    "car": (1344, 0.5579, 0.2501),
    "fire hydrant": (15, 0.3727, 0.2511),
    "motorcycle": (6, 0.3406, 0.2651),
    "person": (309, 0.5949, 0.2503),
    "stop sign": (1, 0.3193, 0.3193),
    "suitcase": (1, 0.2673, 0.2673),
    "traffic light": (318, 0.4510, 0.2511),
    "truck": (145, 0.4746, 0.2504),
    "umbrella": (2, 0.4391, 0.3139),
}
TOTALS = {"frames": 404, "detections": 2221, "masks": 1889}


def main():
    conn = connect()
    cur = conn.cursor()
    ok = True

    for table, expected in TOTALS.items():
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        actual = cur.fetchone()[0]
        ok &= actual == expected
        print(f"{table:<14} expected={expected:>5} actual={actual:>5} "
              f"{'ok' if actual == expected else 'DIFFERENT'}")

    cur.execute("""
        SELECT class_name, COUNT(*), AVG(confidence), MIN(confidence)
        FROM detections GROUP BY class_name
    """)
    found = {name: (n, round(avg, 4), round(low, 4)) for name, n, avg, low in cur.fetchall()}
    print()
    for name in sorted(MLFLOW.keys() | found.keys()):
        same = MLFLOW.get(name) == found.get(name)
        ok &= same
        print(f"{name:<14} expected={MLFLOW.get(name)} actual={found.get(name)} "
              f"{'ok' if same else 'DIFFERENT'}")

    cur.execute("SELECT mining_strategy, COUNT(*), COUNT(DISTINCT frame_id) "
                "FROM retraining_queue GROUP BY 1 ORDER BY 1")
    print("\nretraining queue (undegraded data)")
    for strategy, rows, _ in cur.fetchall():
        print(f"  {strategy:<18} {rows}")
    cur.execute("SELECT COUNT(*), COUNT(DISTINCT frame_id) FROM retraining_queue")
    print("  total rows {}, distinct frames {}".format(*cur.fetchone()))
    conn.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
