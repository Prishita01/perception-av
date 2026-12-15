-- Fails if any detection has a confidence outside [0, 1].
select
    detection_id,
    confidence
from {{ ref('fact_detections') }}
where confidence < 0
   or confidence > 1
