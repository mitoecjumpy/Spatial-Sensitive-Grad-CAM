from typing import Dict, List, Union, Tuple
import torch
from torch import nn
import torch.nn.functional as F

from detectron2.structures import Boxes, Instances


class SSGradCAM(object):
    def __init__(
        self,
        model: nn.Module,
        target_layers: str,
        u: float = 0.01,
    ):
        super().__init__()

        self.model = model
        self.u = u
        self.target_layers = target_layers

        self.features = None
        self.grads = None
        self._register_hook()

    def _get_features_hook(self, module, inputs, output):
        self.features = output

    def _get_grads_hook(self, module, inputs, output):
        def _store_grad(grad):
            self.grads = grad

        output.register_hook(_store_grad)

    def _register_hook(self) -> None:
        for name, module in self.model.named_modules():
            if name == self.target_layers:
                module.register_forward_hook(self._get_features_hook)
                module.register_forward_hook(self._get_grads_hook)

    def _reset_hook(self, target: str = "grads") -> None:
        if target == "features":
            self.features = None
        if target == "grads":
            self.grads = None
        if target == "both":
            self.features = None
            self.grads = None

    def __call__(
        self,
        inputs: List[Dict[str, torch.Tensor]],
        detection_results: Union[List[Instances], Instances],
    ) -> Tuple[List[Instances], List[torch.Tensor]]:
        if isinstance(detection_results, Instances):
            detection_results = [detection_results]
        detection_results, _, scores, _ = self.get_target_preds(detection_results)

        cams: List[torch.Tensor] = []
        for score in scores:
            cam = self.compute_cam_on_target_layer(score)
            self.model.zero_grad()
            self._reset_hook(target="grads")
            cams.append(cam.to("cpu").detach())

        return detection_results, cams

    def get_target_preds(
        self, results: Union[List[Instances], Instances]
    ) -> Tuple[List[Instances], Boxes, torch.Tensor, torch.Tensor]:
        inst = results[0] if isinstance(results, list) else results
        boxes = inst.pred_boxes
        scores = inst.scores
        labels = inst.pred_classes
        return [inst], boxes, scores, labels

    def compute_cam_on_target_layer(self, score: torch.Tensor) -> torch.Tensor:
        score.backward(retain_graph=True)
        feature, grad = self.features, self.grads

        weights_mean = torch.mean(grad, dim=(2, 3), keepdim=True)
        weights_max = torch.amax(grad, dim=(2, 3), keepdim=True)
        # Following the paper, we use GAP and GMP to compute the weights
        weights = (1 - self.u) * weights_mean + self.u * weights_max

        grad_abs = torch.abs(grad)
        grad_abs_max = torch.amax(grad_abs, dim=(2, 3), keepdim=True)
        space_maps = torch.where(grad_abs_max > 0, grad_abs / grad_abs_max, 0)

        cam = feature * weights
        cam = cam * space_maps
        cam = torch.sum(cam, dim=1).squeeze()
        cam = F.relu(cam)

        return cam
