<!--
The minimal writing guide of segmentation's No FB baseline (configs/ablations/no_feedback_minimal.yaml):
the task and the output contract, nothing else. That overlay also sets exemplars_per_batch: 0 and
plain_output_format: true, so no other part of the request adds writing advice back.
This comment is stripped before sending.
-->

Write text-to-image prompts. The generated images will be automatically annotated and used as
training data for a [TARGET] semantic segmentation model. Each prompt should describe a realistic scene containing
a [TARGET].

Each entry has a `text` (the prompt) and a `weight` (an integer: the relative number of images
to generate from that prompt).
