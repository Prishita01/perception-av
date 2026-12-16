# Data notice

Some files in this repository are derived from the **nuScenes** dataset (v1.0-mini),
created by Motional AD Inc. and available at <https://www.nuscenes.org>.

nuScenes is licensed under the
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International licence](https://creativecommons.org/licenses/by-nc-sa/4.0/)
(CC BY-NC-SA 4.0), together with the [nuScenes Terms of Use](https://www.nuscenes.org/terms-of-use).
The terms also cover data derived from the dataset, so the files below are shared under
the same licence and are for **non-commercial use only**.

## Files covered

| Files | Content |
|-------|---------|
| `snapshot/*.csv` | Frame IDs, timestamps and scene details from nuScenes, plus model outputs I computed on the images |
| `dbt/seeds/nuscenes_scenes.csv` | Scene names, descriptions and recording locations from the nuScenes metadata |
| `data/exports/`, `bi/*.csv`, charts in `docs/layers/` | Aggregates and extracts of the files above |

No nuScenes images, lidar, radar or annotations are included in these files.

## Changes made

I ran YOLO26n (detection) and SAM2 (segmentation) on the 404 front camera keyframes and
stored the resulting boxes, confidences and mask areas. Mask shapes are not included.
The steps are in `scripts/layers/rebuild_data.py`.

## Citation

> H. Caesar et al., "nuScenes: A multimodal dataset for autonomous driving", CVPR 2020.

This project is not affiliated with or endorsed by Motional.
