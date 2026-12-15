{{ config(materialized='table') }}

select
    frame_id,
    scene_token,
    row_number() over (
        partition by scene_token
        order by timestamp
    )                               as frame_number,
    timestamp                       as timestamp_us,
    to_timestamp(timestamp / 1e6)   as captured_at,
    camera_channel,
    s3_key
from {{ source('perception', 'frames') }}
