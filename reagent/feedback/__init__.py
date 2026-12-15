"""Feedback and Diagnose (Algorithm 1): what the trained model and the generated data say, turned
into the next iteration's feedback by the diagnosis agent.

The evidence (deterministic, no model calls) is the task's, in reagent/tasks/<task>/evidence.py:
    strata_eval          ModelFeedback: the task's metric per (axis, bin) on the real val split
                         (recall per box for detection, pooled IoU for segmentation, top-1
                         accuracy per image and per class for classification) -> eval.json
    style_strata         the same per capture-style cell, for the style agent  -> style_eval.json
    stage_worst_images   ImageFeedback: the worst real images and their dossiers (classification:
                         the most confused class pairs, as collages)            -> image_eval.json
evidence.py here holds what the tasks share (the cells' example descriptions, style_eval.json).
DistributionFeedback (generated vs real composition) comes from the generate and training stages'
batch_metrics.json and pool_metrics.json; RealizationFeedback is the task's (sections.py): the
required read of the scenes it steered (detection, segmentation), or the delivery audit
(classification).

The agents:
    sections.py     the diagnosis agent's task, gated by the feedback flags, and its inputs on disk
    diagnose.py     the stage: the diagnosis agent (retry, fallback), the style and image agents,
                    and the No FB skip
    qwen_loop.py    the diagnosis agent on the local Qwen server
    agents.py       standing prompts, tools and the in-process MCP server
    tools/          read_artifact (one catalogue per task) and the three submit tools
The Claude and Codex backends are in reagent/backends/.
"""
