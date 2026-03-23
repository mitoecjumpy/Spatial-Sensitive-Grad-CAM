#!/usr/bin/env bash
set -e

###############
METHOD="ssgradcam"
OUTPUTDIR="results_heatmap_detr_ssgradcam"
###############
# METHOD="ssgradcampp"
# OUTPUTDIR="results_heatmap_detr_ssgradcampp"
###############

# Run SSGradCAM on DETR with COCO val split.
python generate_heatmap.py \
  --model_name detr \
  --config configs/detr_256_6_6_torchvision.yaml \
  --weights models/detr/coco/model_final.pth \
  --dataset coco_2017_val \
  --target-layer detr.backbone.0.backbone.res5.2.conv3 \
  --method $METHOD \
  --output-dir $OUTPUTDIR \
  "$@"
