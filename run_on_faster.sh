#!/usr/bin/env bash
set -e

###############
METHOD="ssgradcam"
OUTPUTDIR="results_heatmap_faster_ssgradcam"
###############
# METHOD="ssgradcampp"
# OUTPUTDIR="results_heatmap_faster_ssgradcampp"
###############

# Run SSGradCAM on Faster R-CNN with COCO val split.
python generate_heatmap.py \
  --model_name faster_r_cnn \
  --config configs/faster_rcnn_R_50_FPN_1x.yaml \
  --weights models/faster_r_cnn/coco/fpn/model_final.pkl \
  --dataset coco_2017_val \
  --target-layer backbone.bottom_up.res5.2.conv3 \
  --method $METHOD \
  --output-dir $OUTPUTDIR\
  "$@"
