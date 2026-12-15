{{ config(materialized='table') }}

-- Rolling mean confidence per class over the last 7 frames of the scene.
-- RANGE on frame_number covers the current frame and the 6 before it, whether or not
-- the class was detected in all of them. Frames without the class have no confidence,
-- so they are not averaged and frames_in_window drops below 7.
-- The window restarts for every scene because scenes are separate recordings.
with class_frame as (

    select
        f.scene_token,
        f.frame_id,
        f.class_id,
        count(*)          as detection_count,
        avg(f.confidence) as mean_confidence
    from {{ ref('fact_detections') }} f
    group by f.scene_token, f.frame_id, f.class_id

),

rolling as (

    select
        cf.*,
        fr.frame_number,
        fr.captured_at,
        avg(cf.mean_confidence) over last_7 as rolling_7_frame_confidence,
        count(*) over last_7                as frames_in_window
    from class_frame cf
    join {{ ref('dim_frame') }} fr
        on cf.frame_id = fr.frame_id
    window last_7 as (
        partition by cf.scene_token, cf.class_id
        order by fr.frame_number
        range between 6 preceding and current row
    )

)

select
    r.frame_id || '-' || r.class_id as frame_class_key,
    r.scene_token,
    s.scene_name,
    s.is_night,
    r.frame_id,
    r.frame_number,
    r.captured_at,
    r.class_id,
    c.class_name,
    r.detection_count,
    r.mean_confidence,
    r.rolling_7_frame_confidence,
    r.frames_in_window
from rolling r
join {{ ref('dim_class') }} c
    on r.class_id = c.class_id
join {{ ref('dim_scene') }} s
    on r.scene_token = s.scene_token
