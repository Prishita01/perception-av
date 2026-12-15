{{ config(materialized='table') }}

with frame_bounds as (

    select
        scene_token,
        count(*)       as frame_count,
        min(timestamp) as first_timestamp,
        max(timestamp) as last_timestamp
    from {{ source('perception', 'frames') }}
    group by scene_token

)

select
    b.scene_token,
    s.scene_name,
    s.description,
    s.location,
    s.date_captured,
    s.description like 'Night%'                               as is_night,
    b.frame_count,
    to_timestamp(b.first_timestamp / 1e6)                     as started_at,
    to_timestamp(b.last_timestamp / 1e6)                      as ended_at,
    ((b.last_timestamp - b.first_timestamp) / 1e6)::numeric(10, 2) as duration_seconds
from frame_bounds b
left join {{ ref('nuscenes_scenes') }} s
    on b.scene_token = s.scene_token
