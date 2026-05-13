from typing import Dict, List, Optional, Tuple
import torch

from detectron2.layers import cat, cross_entropy
from detectron2.modeling.roi_heads.fast_rcnn import  FastRCNNOutputLayers
from .clip import ClipPredictor
#ROI 盒子分类/回归头的具体实现。
#继承继承FastRCNNOutputLayers
# 用 CLIP 做 ROI 的类别打分，
# 同时保留常规的 bbox 回归，
# 替换掉标准 Faster R-CNN 的纯线性分类头。
class ClipFastRCNNOutputLayers(FastRCNNOutputLayers):
#
    def __init__(self,cfg, input_shape, clsnames) -> None:
        super().__init__(cfg, input_shape)
        #CLIP_IMAGE_ENCODER_NAME: 'RN101'
        #ClipFastRCNNOutputLayers的分类头，用的RN101
        use_learnable_prompt = cfg.MODEL.PROMPT_LEARNER.ENABLED
        self.cls_score = ClipPredictor(
            cfg.MODEL.CLIP_IMAGE_ENCODER_NAME, 
            input_shape.channels, 
            cfg.MODEL.DEVICE,
            clsnames,
            cfg=cfg,
            use_learnable_prompt=use_learnable_prompt
        )
    def forward(self,x,gfeat=None,scale_ids=None):

        if isinstance(x,list):
            scores = self.cls_score(x[0],gfeat,scale_ids=scale_ids)
            proposal_deltas = self.bbox_pred(x[1])
        else: 
            scores = self.cls_score(x,gfeat,scale_ids=scale_ids)
            proposal_deltas = self.bbox_pred(x)

        return scores, proposal_deltas  

    def losses(self, predictions, proposals):
        losses = super().losses(predictions, proposals)
        if self.cls_score.latest_prompt_aux_loss is not None:
            losses["loss_prompt_consistency"] = self.cls_score.latest_prompt_aux_loss
        return losses


