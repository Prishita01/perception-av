"""The Spark job reads the snapshot files; dbt reads Postgres. Both must agree.

Needs the warehouse database loaded and `dbt build` run first.
"""
import pytest
import frame_stats
from db import SNAPSHOT, connect


@pytest.fixture(scope="module")
def spark_output(tmp_path_factory):
    out = tmp_path_factory.mktemp("spark_output")
    spark = frame_stats.local_session()
    frame_stats.run(spark, SNAPSHOT, out)
    yield lambda name: spark.read.parquet(str(out / name)).collect()
    spark.stop()


def query(sql):
    conn = connect()
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
            return cur.fetchall()
    finally:
        conn.close()


def test_class_counts_match_fact_table(spark_output):
    from_spark = {r.class_name: r.detection_count for r in spark_output("class_stats")}
    from_dbt = dict(query("""
        SELECT c.class_name, COUNT(*)
        FROM analytics.fact_detections f
        JOIN analytics.dim_class c USING (class_id)
        GROUP BY c.class_name
    """))
    assert from_dbt, "fact_detections is empty"
    assert from_spark == from_dbt


def test_scene_class_stats_match_fact_table(spark_output):
    from_spark = {
        (r.scene_token, r.class_id): r for r in spark_output("scene_class_stats")
    }
    from_dbt = query("""
        SELECT scene_token, class_id, COUNT(*), AVG(confidence),
               percentile_cont(0.95) WITHIN GROUP (ORDER BY confidence),
               COUNT(mask_area),
               percentile_cont(0.5) WITHIN GROUP (ORDER BY mask_area)
        FROM analytics.fact_detections
        GROUP BY scene_token, class_id
    """)
    assert len(from_spark) == len(from_dbt)
    for scene, class_id, count, mean, p95, masks, median_area in from_dbt:
        row = from_spark[(scene, class_id)]
        assert row.detection_count == count
        assert row.mean_confidence == pytest.approx(mean)
        assert row.p95_confidence == pytest.approx(p95)
        assert row.mask_count == masks
        assert row.mask_area_p50 == pytest.approx(median_area)
