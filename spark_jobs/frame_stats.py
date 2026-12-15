"""Local PySpark batch job: per-scene and per-class detection statistics.

Reads the detection and segmentation outputs in snapshot/ and writes Parquet to
data/spark_output/:

    scene_class_stats/  one row per scene and class, partitioned by scene_token
    scene_stats/        one row per scene
    class_stats/        one row per class

    python spark_jobs/frame_stats.py [--input snapshot] [--output data/spark_output]

Needs Java 17 or 21.
"""
import argparse
import pathlib
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

REPO = pathlib.Path(__file__).resolve().parents[1]

# Explicit schemas: inference would need an extra pass and could change types silently.
FRAMES = ("frame_id STRING, scene_token STRING, timestamp BIGINT, "
          "camera_channel STRING, s3_key STRING")
DETECTIONS = ("id INT, frame_id STRING, class_id INT, class_name STRING, confidence DOUBLE, "
              "bbox_x_min DOUBLE, bbox_y_min DOUBLE, bbox_x_max DOUBLE, bbox_y_max DOUBLE")
MASKS = "id INT, frame_id STRING, detection_id INT, class_name STRING, area INT"


def local_session():
    return (
        SparkSession.builder.master("local[*]")
        .appName("frame_stats")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.ui.enabled", "false")
        # the default of 200 shuffle partitions is far too many for this data size
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def read_csv(spark, path, schema):
    # FAILFAST stops the job on a malformed row instead of loading it as nulls
    return spark.read.csv(str(path), schema=schema, header=True, mode="FAILFAST")


def stats():
    """Aggregations shared by all three outputs. Mask columns ignore unsegmented detections."""
    return [
        F.count("*").alias("detection_count"),
        F.avg("confidence").alias("mean_confidence"),
        F.percentile("confidence", F.lit(0.95)).alias("p95_confidence"),
        F.count("area").alias("mask_count"),
        F.avg("area").alias("mask_area_mean"),
        F.min("area").alias("mask_area_min"),
        F.percentile("area", F.lit(0.25)).alias("mask_area_p25"),
        F.percentile("area", F.lit(0.50)).alias("mask_area_p50"),
        F.percentile("area", F.lit(0.75)).alias("mask_area_p75"),
        F.percentile("area", F.lit(0.95)).alias("mask_area_p95"),
        F.max("area").alias("mask_area_max"),
    ]


def run(spark, input_dir, output_dir):
    input_dir, output_dir = pathlib.Path(input_dir), pathlib.Path(output_dir)
    frames = read_csv(spark, input_dir / "frames.csv", FRAMES)
    detections = read_csv(spark, input_dir / "detections.csv", DETECTIONS)
    masks = read_csv(spark, input_dir / "masks.csv", MASKS)

    enriched = (
        detections
        .join(F.broadcast(frames.select("frame_id", "scene_token")), "frame_id")
        .join(masks.select(F.col("detection_id").alias("id"), "area"), "id", "left")
        .cache()
    )
    rows = {"frames": frames.count(), "detections": detections.count(),
            "masks": masks.count(), "joined": enriched.count()}
    if rows["joined"] != rows["detections"]:
        raise ValueError(f"join changed the number of detections: {rows}")

    by_scene_class = enriched.groupBy("scene_token", "class_id", "class_name").agg(*stats())
    by_scene = enriched.groupBy("scene_token").agg(*stats())
    by_class = enriched.groupBy("class_id", "class_name").agg(*stats())

    (by_scene_class.repartition("scene_token").write.mode("overwrite")
        .partitionBy("scene_token").parquet(str(output_dir / "scene_class_stats")))
    by_scene.coalesce(1).write.mode("overwrite").parquet(str(output_dir / "scene_stats"))
    by_class.coalesce(1).write.mode("overwrite").parquet(str(output_dir / "class_stats"))

    enriched.unpersist()
    return rows


def main():
    parser = argparse.ArgumentParser(description="Per-scene and per-class detection statistics")
    parser.add_argument("--input", default=REPO / "snapshot")
    parser.add_argument("--output", default=REPO / "data" / "spark_output")
    args = parser.parse_args()

    start = time.perf_counter()
    spark = local_session()
    spark.sparkContext.setLogLevel("ERROR")
    ready = time.perf_counter()
    rows = run(spark, args.input, args.output)
    done = time.perf_counter()

    for name in ("scene_class_stats", "scene_stats", "class_stats"):
        print(f"{name}: {spark.read.parquet(str(pathlib.Path(args.output) / name)).count()} rows")
    print(f"input rows: frames={rows['frames']} detections={rows['detections']} "
          f"masks={rows['masks']} total={rows['frames'] + rows['detections'] + rows['masks']}")
    print(f"session start {ready - start:.1f}s, job {done - ready:.1f}s")
    spark.stop()


if __name__ == "__main__":
    main()
