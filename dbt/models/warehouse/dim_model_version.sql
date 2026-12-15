{{ config(materialized='table') }}

-- The detections table has no model column. Every detection so far was written by
-- inference/detect.py with pretrained yolo26n.pt, so there is one version here.
-- The fine-tuned model was only evaluated and never wrote detections.
select
    '{{ var("detection_model_version", "yolo26n-pretrained-coco") }}'::varchar(100) as model_version_key,
    'yolo26n'::varchar(50)                           as model_name,
    'pretrained-coco'::varchar(50)                   as weights,
    '0c9ca5314c994568afe68fb7ec360ad2'::varchar(32)  as baseline_mlflow_run_id
