from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from detectron2 import model_zoo
from detectron2.config import CfgNode, get_cfg
from detectron2.structures import Instances


def build_cfg(args) -> CfgNode:
    cfg = get_cfg()

    if args.model_name == "detr":
        # Register DETR-specific config keys before merging YAML
        from src.models.detr.d2.detr import add_detr_config

        add_detr_config(cfg)

    config_path = Path(args.config)
    default_weights: Optional[str] = None
    if config_path.exists():
        cfg.merge_from_file(str(config_path))
        default_weights = args.weights
    else:
        try:
            cfg.merge_from_file(model_zoo.get_config_file(args.config))
            default_weights = model_zoo.get_checkpoint_url(args.config)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Config '{args.config}' not found locally or in Detectron2 model_zoo"
            ) from exc

    cfg.MODEL.WEIGHTS = args.weights or default_weights
    # Use custom ROI heads (with a custom Fast R-CNN box predictor) for Faster R-CNN
    # without modifying detectron2 sources.
    if args.model_name == "faster_r_cnn" and hasattr(cfg.MODEL, "ROI_HEADS"):
        cfg.MODEL.ROI_HEADS.NAME = "CustomStandardROIHeads"
    if hasattr(cfg.MODEL, "ROI_HEADS"):
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.score_thresh
    cfg.DATASETS.TEST = (args.dataset,)
    cfg.freeze()
    return cfg


def resolve_target_layer(model: torch.nn.Module, layer_name: str) -> str:
    modules = dict(model.named_modules())
    if layer_name not in modules:
        raise ValueError(f"Layer '{layer_name}' not found in model.")
    return layer_name


def move_to_device(
    sample: Dict[str, torch.Tensor], device: torch.device
) -> Dict[str, torch.Tensor]:
    moved = {}
    for k, v in sample.items():
        moved[k] = v.to(device) if isinstance(v, torch.Tensor) else v
    return moved


def load_test_image(path: Path) -> Dict[str, torch.Tensor]:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    img = img.astype(np.float32)
    h, w = img.shape[:2]
    img_tensor = torch.from_numpy(img).permute(2, 0, 1)  # BGR, CHW, 0-255
    return {"image": img_tensor, "height": h, "width": w, "file_name": str(path)}


def select_detections(
    instances: Instances, score_thresh: float, topk: int
) -> List[int]:
    keep = (instances.scores >= score_thresh).nonzero(as_tuple=True)[0]
    if len(keep) == 0:
        return []
    ordered = keep[torch.argsort(instances.scores[keep], descending=True)]
    return ordered[:topk].tolist()
