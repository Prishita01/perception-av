{{ config(materialized='table') }}

-- Starts from dim_frame so that frames without detections count as 0
-- instead of disappearing from the sequence.
with frame_counts as (

    select
        fr.frame_id,
        fr.scene_token,
        fr.frame_number,
        fr.captured_at,
        count(f.detection_id) as detection_count
    from {{ ref('dim_frame') }} fr
    left join {{ ref('fact_detections') }} f
        on fr.frame_id = f.frame_id
    group by fr.frame_id, fr.scene_token, fr.frame_number, fr.captured_at

),

with_previous as (

    select
        *,
        lag(detection_count) over (
            partition by scene_token
            order by frame_number
        ) as previous_detection_count
    from frame_counts

)

select
    frame_id,
    scene_token,
    frame_number,
    captured_at,
    detection_count,
    previous_detection_count,
    detection_count - previous_detection_count as detection_count_change
from with_previous
