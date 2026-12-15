"""The analysis of the real set R, built once per class and fold by scripts/analyze.py, before any run:

    rho.py      rho_R (val_reference.json): the properties of every val image in the task's unit,
                measured with the runs' own instrument (properties/geometric.py, the segmentation
                mask metrics, properties/vlm.py)
    style.py    the capture-style reference (style_reference/val_<model>.yaml): six facets and two
                free-text fields per val image, one Qwen call each. Detection and segmentation share
                one instrument (assets/style_instrument/capture_style_v1.yaml), classification has
                its own (cls_style_v1.yaml)
    probe.py    classification's teacher probe (teacher_probe.pt): a linear probe on frozen DINOv3-B
                features of the fold's val images

Blockiness (blockiness/val.json) is generation/augment.py's `val_blockiness`. Everything lands in
`<data root>/<dataset>/<class>/analysis/fold_<NNNN>/` (rundir.Run's paths); runs only read it.
"""
