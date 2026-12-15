{{ config(materialized='table') }}

-- Rank 1 is the most confident detection in the frame. Ties share a rank.
with detections as (

    select
        f.detection_id,
        f.frame_id,
        f.scene_token,
        c.class_name,
        f.confidence
    from {{ ref('fact_detections') }} f
    join {{ ref('dim_class') }} c
        on f.class_id = c.class_id

)

select
    detection_id,
    frame_id,
    scene_token,
    class_name,
    confidence,
    dense_rank() over (
        partition by frame_id
        order by confidence desc
    )                                        as confidence_rank,
    count(*) over (partition by frame_id)    as detections_in_frame
from detections
