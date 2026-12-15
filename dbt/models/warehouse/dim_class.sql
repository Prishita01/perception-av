{{ config(materialized='table') }}

-- Classes the model has actually predicted, keyed by their COCO class id.
with predicted as (

    select distinct
        class_id,
        class_name
    from {{ source('perception', 'detections') }}

)

select
    class_id,
    class_name,
    case
        when class_name in ('car', 'truck', 'bus', 'motorcycle', 'bicycle') then 'vehicle'
        when class_name = 'person' then 'person'
        when class_name in ('traffic light', 'stop sign') then 'traffic control'
        else 'other'
    end as class_group
from predicted
