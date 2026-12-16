"""Recompute the three analysis models in pandas and compare them with the dbt tables.

The pandas side reads only snapshot/*.csv. Every column is compared: floats within
1e-9, everything else (integers, nulls, text, timestamps) exactly.
Needs the warehouse database loaded and `dbt build` run first.
"""
import pandas as pd
import pytest
from db import SNAPSHOT, connect

TOLERANCE = 1e-9
WINDOW = 7  # the current frame and the 6 frame numbers before it


def read_snapshot(name):
    # the default float parser can be off in the last digit, which could break ties
    return pd.read_csv(SNAPSHOT / f"{name}.csv", float_precision="round_trip")


@pytest.fixture(scope="module")
def frames():
    df = read_snapshot("frames").sort_values(["scene_token", "timestamp"], ignore_index=True)
    assert not df.duplicated(["scene_token", "timestamp"]).any(), "frame order is ambiguous"
    df["frame_number"] = df.groupby("scene_token").cumcount() + 1
    df["captured_at"] = pd.to_datetime(df["timestamp"], unit="us", utc=True)
    return df[["frame_id", "scene_token", "frame_number", "captured_at"]]


@pytest.fixture(scope="module")
def detections(frames):
    df = read_snapshot("detections").rename(columns={"id": "detection_id"})
    return df.merge(frames, on="frame_id", validate="many_to_one")


def fetch(table):
    conn = connect()
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT * FROM analytics.{table}")
            columns = [c.name for c in cur.description]
            return [dict(zip(columns, row)) for row in cur.fetchall()]
    finally:
        conn.close()


def same(actual, expected, is_float):
    if actual is None or expected is None:
        return actual is expected
    if is_float:
        return abs(actual - expected) <= TOLERANCE
    return actual == expected


def assert_table_matches(table, expected, key, float_columns, row_count):
    actual = fetch(table)
    assert len(actual) == row_count
    assert len(expected) == row_count

    as_objects = expected.astype(object).where(expected.notna(), None)
    expected_rows = {row[key]: row for row in as_objects.to_dict("records")}
    actual_rows = {row[key]: row for row in actual}
    assert len(expected_rows) == len(actual_rows) == row_count, f"{key} is not unique"
    assert actual_rows.keys() == expected_rows.keys()
    assert set(actual[0]) == set(expected.columns)

    differences = [
        f"{key}={k} {column}: dbt={actual_rows[k][column]!r} pandas={row[column]!r}"
        for k, row in expected_rows.items()
        for column in expected.columns
        if not same(actual_rows[k][column], row[column], column in float_columns)
    ]
    assert not differences, f"{len(differences)} differences, first 5: {differences[:5]}"


def test_rolling_class_confidence(frames, detections):
    per_frame = (
        detections.groupby(["scene_token", "class_id", "class_name", "frame_number"])["confidence"]
        .agg(detection_count="size", mean_confidence="mean")
        .reset_index()
    )

    # One row per frame number and one column per class, with a gap where the class is
    # missing. Seven rows are then always seven frame numbers, and gaps are skipped.
    windows = []
    for scene, scene_frames in frames.groupby("scene_token"):
        grid = (
            per_frame[per_frame["scene_token"] == scene]
            .pivot(index="frame_number", columns="class_id", values="mean_confidence")
            .reindex(scene_frames["frame_number"])
        )
        rolling = grid.rolling(WINDOW, min_periods=1)
        windows.append(
            pd.DataFrame({
                "rolling_7_frame_confidence": rolling.mean().stack(),
                "frames_in_window": rolling.count().stack(),
            }).reset_index().assign(scene_token=scene)
        )

    scenes = read_snapshot("scenes")
    scenes["is_night"] = scenes["description"].str.startswith("Night")
    expected = (
        per_frame
        .merge(pd.concat(windows), on=["scene_token", "class_id", "frame_number"],
               how="left", validate="one_to_one")
        .merge(frames, on=["scene_token", "frame_number"], validate="many_to_one")
        .merge(scenes[["scene_token", "scene_name", "is_night"]], on="scene_token",
               validate="many_to_one")
    )
    expected["frames_in_window"] = expected["frames_in_window"].astype("int64")
    expected["frame_class_key"] = expected["frame_id"] + "-" + expected["class_id"].astype(str)

    assert_table_matches(
        "rolling_class_confidence", expected, key="frame_class_key",
        float_columns={"mean_confidence", "rolling_7_frame_confidence"}, row_count=775)


def test_detection_confidence_rank(detections):
    expected = detections[
        ["detection_id", "frame_id", "scene_token", "class_name", "confidence"]].copy()
    by_frame = expected.groupby("frame_id")["confidence"]
    expected["confidence_rank"] = by_frame.rank(method="dense", ascending=False).astype("int64")
    expected["detections_in_frame"] = by_frame.transform("size")

    assert_table_matches(
        "detection_confidence_rank", expected, key="detection_id",
        float_columns={"confidence"}, row_count=2221)


def test_frame_count_change(frames, detections):
    expected = frames.copy()
    counts = detections["frame_id"].value_counts()
    # Int64 keeps whole numbers next to nulls
    expected["detection_count"] = (
        expected["frame_id"].map(counts).fillna(0).astype("Int64"))
    by_scene = expected.groupby("scene_token")["detection_count"]
    expected["previous_detection_count"] = by_scene.shift(1)
    expected["detection_count_change"] = by_scene.diff()
    assert expected["detection_count_change"].isna().sum() == 10  # first frame of each scene

    assert_table_matches(
        "frame_count_change", expected, key="frame_id", float_columns=set(), row_count=404)
