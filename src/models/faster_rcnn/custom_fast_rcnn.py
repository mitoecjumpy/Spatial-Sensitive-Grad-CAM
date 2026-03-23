"""
Custom Fast R-CNN box predictor that can be used without modifying detectron2 source.

Instantiate this class in a custom ROIHeads to swap the box predictor while keeping the
rest of detectron2 intact. By default it behaves the same as FastRCNNOutputLayers; override
methods to customize behaviour.
"""

from __future__ import annotations

from typing import Dict, List

import torch
from detectron2.modeling.roi_heads.fast_rcnn import FastRCNNOutputLayers

# Copyright (c) Facebook, Inc. and its affiliates.
import logging
from typing import Callable, Dict, List, Optional, Tuple, Union
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.data.detection_utils import get_fed_loss_cls_weights
from detectron2.layers import ShapeSpec, batched_nms, cat, cross_entropy, nonzero_tuple
from detectron2.modeling.box_regression import (
    Box2BoxTransform,
    _dense_box_regression_loss,
)
from detectron2.structures import Boxes, Instances
from detectron2.utils.events import get_event_storage


class CustomFastRCNNOutputLayers(FastRCNNOutputLayers):
    """
    Example subclass of FastRCNNOutputLayers used as a box predictor.

    Add your custom logic by overriding specific methods; by default it defers to the
    base implementation so behaviour stays unchanged until you modify it.
    """

    # Example override template (no behaviour change). Uncomment and adapt as needed.
    # def losses(
    #     self, predictions: List[torch.Tensor], proposals: List[torch.Tensor]
    # ) -> Dict[str, torch.Tensor]:
    #     return super().losses(predictions, proposals)

    # def inference(
    #     self,
    #     predictions: List[torch.Tensor],
    #     proposals: List[torch.Tensor],
    # ) -> List[Dict[str, torch.Tensor]]:
    #     return super().inference(predictions, proposals)
    def forward(self, x):
        """
        Args:
            x: per-region features of shape (N, ...) for N bounding boxes to predict.

        Returns:
            (Tensor, Tensor):
            First tensor: shape (N,K+1), scores for each of the N box. Each row contains the
            scores for K object categories and 1 background class.

            Second tensor: bounding box regression deltas for each box. Shape is shape (N,Kx4),
            or (N,4) for class-agnostic regression.
        """
        if x.dim() > 2:
            x = torch.flatten(x, start_dim=1)
        scores = self.cls_score(x)
        proposal_deltas = self.bbox_pred(x)

        self.logits = scores
        self.box_deltas = proposal_deltas

        return scores, proposal_deltas

    def predict_boxes(
        self, predictions: Tuple[torch.Tensor, torch.Tensor], proposals: List[Instances]
    ):
        """
        Args:
            predictions: return values of :meth:`forward()`.
            proposals (list[Instances]): proposals that match the features that were
                used to compute predictions. The ``proposal_boxes`` field is expected.

        Returns:
            list[Tensor]:
                A list of Tensors of predicted class-specific or class-agnostic boxes
                for each image. Element i has shape (Ri, K * B) or (Ri, B), where Ri is
                the number of proposals for image i and B is the box dimension (4 or 5)
        """
        if not len(proposals):
            return []
        _, proposal_deltas = predictions
        num_prop_per_image = [len(p) for p in proposals]
        proposal_boxes = cat([p.proposal_boxes.tensor for p in proposals], dim=0)
        predict_boxes = self.box2box_transform.apply_deltas(
            proposal_deltas,
            proposal_boxes,
        )  # Nx(KxB)

        self.predicted_boxes = predict_boxes

        return predict_boxes.split(num_prop_per_image)
