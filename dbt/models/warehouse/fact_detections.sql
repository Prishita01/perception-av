{{ config(materialized='table') }}

-- Grain: one row per detection.
with detections as (

    select * from {{ source('perception', 'detections') }}

),

enriched as (

    -- existing staging model: adds the scene and the box area
    select
        id,
        scene_token,
        bbox_area
    from {{ ref('stg_detections') }}

),

masks as (

    select
        detection_id,
        area
    from {{ source('perception', 'masks') }}

)

select
    d.id                        as detection_id,
    d.frame_id,
    e.scene_token,
    d.class_id,
    '{{ var("detection_model_version", "yolo26n-pretrained-coco") }}'::varchar(100) as model_version_key,
    d.confidence,
    d.bbox_x_min,
    d.bbox_y_min,
    d.bbox_x_max,
    d.bbox_y_max,
    e.bbox_area,
    m.detection_id is not null  as has_mask,
    m.area                      as mask_area
from detections d
join enriched e
    on d.id = e.id
left join masks m
    on d.id = m.detection_id
