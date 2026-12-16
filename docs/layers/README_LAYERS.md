# Analytics layer

I added this layer on top of the perception pipeline. It takes a snapshot of the
pipeline's outputs (404 frames, 2,221 detections and 1,889 masks from nuScenes mini) and
turns it into tested warehouse tables, a statistics notebook and two independent
cross-checks. It runs on a laptop and needs no cloud account.

## What each part does

| Part | Where | What it does |
|------|-------|--------------|
| Snapshot | `snapshot/` | The pipeline outputs as CSV files. Everything below starts from these. |
| Loader | `scripts/layers/load_snapshot.py` | Loads the snapshot into a local Postgres database. |
| Warehouse models | `dbt/models/warehouse/` | A star schema: `fact_detections` with scene, frame, class and model version dimensions. |
| Analysis models | `dbt/models/analysis/` | Window functions: 7-frame rolling confidence, confidence rank within a frame, and change in detection count between frames. |
| Spark job | `spark_jobs/frame_stats.py` | Computes per-scene and per-class statistics from the CSV files. |
| Airflow DAG (optional) | `airflow/dags_layers/` | Runs the Spark job from Airflow, by hand only. |
| Cross-checks | `tests/layers/` | Recompute results in pandas and Spark and compare them with the dbt tables. |
| Notebook | `notebooks/eda_detections.ipynb` | Charts, and a day vs night test on car confidence. |
| Rebuild scripts (optional) | `scripts/layers/rebuild_data.py` | Recreate the pipeline outputs from the nuScenes mini images. They need the dataset and `requirements-layers-rebuild.txt`. |
| CI | `.github/workflows/layers-ci.yml` | Runs the load, the dbt build, the cross-checks and the notebook. |

## How to run it

You need Docker, Python 3.12 and Java 17 or 21 (for Spark). If `java -version` shows
another version, point `JAVA_HOME` at 17 or 21 first. From the root of a fresh clone:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-layers.txt

# local Postgres on port 5433
docker compose -f docker-compose.layers.yml up -d --wait warehouse-db

# load the snapshot (this replaces the tables in the local database)
python scripts/layers/load_snapshot.py

# build and test the models
(cd dbt && dbt build --profiles-dir profiles_layers)

# compare the dbt tables with pandas and Spark
python -m pytest tests/layers -v
```

The notebook reads only the CSV files, so it does not need the database. This command
also rewrites the charts in `docs/layers/`:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/eda_detections.ipynb
```

To run the Spark job on its own (it writes Parquet to `data/spark_output/`):

```bash
python spark_jobs/frame_stats.py
```

To run it from Airflow instead, start the container below, open <http://localhost:8081> and
trigger `spark_frame_stats`:

```bash
docker compose -f docker-compose.layers.yml up -d airflow-spark
```

To stop the database, run `docker compose -f docker-compose.layers.yml down`.

## Models

![dbt lineage graph](dbt_lineage.png)

## How I check the numbers

- **dbt tests** cover keys, nulls, relationships and value ranges.
- **pandas** recomputes all three analysis models from the CSV files, without reusing the
  SQL. Every row and column is compared. Floats must match within 1e-9, and everything
  else must match exactly.
- **Spark** recomputes detection counts per class. For each scene and class it also
  recomputes the count, mean and 95th percentile confidence, mask count and median mask
  area. The tests compare these with `fact_detections`.

## What the data looks like

Cars make up most of the detections, and several classes have only a handful.

![Detections per class](eda_detections_per_class.png)

![Confidence histograms for classes with at least 50 detections](eda_confidence_by_class.png)

![Detections per frame for each scene](eda_detections_per_frame.png)

### Is car confidence different at night?

I can't tell from this data. A test on individual detections gives a very small p-value
(5.01e-07), but it treats detections from the same scene as independent, and they are not.
When I shuffle the night label between whole scenes instead, the p-value is between 0.075
and 0.325, depending on the statistic.

![Median car confidence per scene](eda_car_confidence_by_scene.png)

![KS D for all 120 ways to label 3 scenes as night](eda_permutation_ks.png)

## Limitations

- **There are only 10 scenes.** Seven are day and three are night, so any comparison
  between scenes has little power. Not finding a night effect does not mean there is none.
- **Night and location cannot be separated.** All three night scenes are from Holland
  Village in Singapore, and no day scene is.
- **Missed objects are invisible.** Confidence exists only for objects the model detected,
  so it says nothing about what the model missed. 15 of the 404 frames have no detections
  at all: 3 day and 12 night. This data can't show whether those frames were empty or the
  model missed something. To get the counts after `dbt build`:

  ```bash
  docker compose -f docker-compose.layers.yml exec -T warehouse-db psql -U perception -c "
    SELECT CASE WHEN s.is_night THEN 'night' ELSE 'day' END AS period,
           COUNT(*) AS zero_detection_frames
    FROM analytics.frame_count_change f
    JOIN analytics.dim_scene s USING (scene_token)
    WHERE f.detection_count = 0
    GROUP BY 1 ORDER BY 1"
  ```

- **The Spark job is a small local batch job.** It reads 4,514 rows on one machine. I use
  it as a cross-check on the dbt tables. The data does not need Spark.

## Data licence

The snapshot and the charts are derived from nuScenes and are for non-commercial use only.
See [DATA_NOTICE.md](../../DATA_NOTICE.md).
