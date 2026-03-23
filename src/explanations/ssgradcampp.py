from typing import Dict, List, Union, Tuple
import torch
from torch import nn
import torch.nn.functional as F

from detectron2.structures import Boxes, Instances

from src.explanations.ssgradcam import SSGradCAM


class SSGradCAMPP(SSGradCAM):
    def __init__(
        self,
        model: nn.Module,
        target_layers: str,
        model_name: str = "faster_r_cnn",
    ):
        super().__init__(model, target_layers)
        self.model_name = model_name

    def __call__(
        self,
        inputs: List[Dict[str, torch.Tensor]],
        detection_results: Union[List[Instances], Instances],
    ) -> Tuple[List[Instances], List[torch.Tensor]]:
        if isinstance(detection_results, Instances):
            detection_results = [detection_results]
        detection_results, boxes, scores, labels = self.get_target_preds(
            detection_results
        )
        image_size = detection_results[0].image_size

        cams: List[torch.Tensor] = []
        for i in range(len(scores)):
            logit = self.get_logit(
                boxes[i],
                scores[i],
                labels[i],
                image_size,
            )
            cam = self.compute_cam_on_target_layer(logit)
            self.model.zero_grad()
            self._reset_hook(target="grads")
            cams.append(cam.to("cpu").detach())

        return detection_results, cams

    def get_logit(
        self,
        box: Boxes,
        score: torch.Tensor,
        label: torch.Tensor,
        image_size: Tuple[int, int],
    ) -> torch.Tensor:
        if self.model_name == "faster_r_cnn":
            _pred_boxes = self.model.roi_heads.box_predictor.predicted_boxes
            num_bbox_reg_classes = _pred_boxes.shape[1] // 4
            # Convert to Boxes to use the `clip` function ...
            _pred_boxes = Boxes(_pred_boxes.reshape(-1, 4))
            _pred_boxes.clip(image_size)
            _pred_boxes = _pred_boxes.tensor.view(
                -1, num_bbox_reg_classes, 4
            )  # R x C x 4
            _pred_boxes = _pred_boxes[:, label, :]
            matchings = _pred_boxes == box.tensor
            left_id = torch.sum(matchings, dim=-1) == 4
            if torch.sum(left_id) > 1:
                _left_id = torch.zeros_like(left_id)
                _target_id = torch.where(left_id == 1)[0][0]
                _left_id[_target_id] = True
                left_id = _left_id
            _logits = self.model.roi_heads.box_predictor.logits
            _logits = _logits[:, label]
            logit = _logits[left_id]
        if self.model_name == "detr":
            _scores, _labels = F.softmax(
                self.model.output["pred_logits"].detach(), dim=-1
            )[:, :, :-1].max(-1)
            target_id = torch.logical_and(_scores == score, _labels == label).squeeze()
            _logit = self.model.output["pred_logits"][0, target_id, :].squeeze()
            logit = _logit[label]

        return logit

    def compute_cam_on_target_layer(self, score: torch.Tensor) -> torch.Tensor:
        score.backward(retain_graph=True)
        feature, grad = self.features, self.grads

        # Following Grad-CAM++, we compute 2nd- and 3rd-order terms
        # as squared/cubed first-order gradients using the penultimate-layer scores.
        second_derivative = grad * grad
        triple_derivative = second_derivative * grad

        target_regions = (
            torch.sum(torch.abs(grad) > 0, dim=1).squeeze() > 0
        )  # Binary mask M
        feature_target = feature * target_regions[None, None, ...]
        conv_sum = torch.sum(feature_target, axis=(2, 3), keepdim=True)

        alpha_num = second_derivative
        alpha_denom = (
            2 * second_derivative * target_regions + conv_sum * triple_derivative + 1e-7
        )
        alpha = alpha_num / alpha_denom

        weights = alpha * F.relu(grad)
        weights = torch.sum(weights, axis=(2, 3), keepdim=True)

        grad_abs = torch.abs(grad)
        grad_abs_max = torch.amax(grad_abs, dim=(2, 3), keepdim=True)
        space_maps = torch.where(grad_abs_max > 0, grad_abs / grad_abs_max, 0)

        cam = feature * weights
        cam = cam * space_maps
        cam = torch.sum(cam, dim=1).squeeze()
        cam = F.relu(cam)

        return cam
