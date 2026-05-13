import torch 
import torch.nn as nn
import torch.nn.functional as F

import torchvision.transforms as T

from detectron2.modeling import BACKBONE_REGISTRY, Backbone, ShapeSpec
from ipdb import set_trace as stxx

@BACKBONE_REGISTRY.register()
class ClipRN101(Backbone):
    def __init__(self, cfg, clip_visual):
        super().__init__()
        self.enc = None
        self.unfreeze = cfg.MODEL.BACKBONE.UNFREEZE 
        self.proj = nn.Linear(512,512)
        self.global_proj = nn.Linear(512,512)
        self.use_proj = cfg.MODEL.USE_PROJ 
        self.visual_prompt_state = None
        

    def set_backbone_model(self,model):
        self.enc = model
        for name,val in self.enc.named_parameters():
            head = name.split('.')[0]
            if head not in self.unfreeze:
                val.requires_grad = False
            else:
                val.requires_grad = True
        
        self.backbone_unchanged = nn.Sequential(*self.enc.layer3[:19])

    def set_visual_prompt_state(self, prompt_state):
        self.visual_prompt_state = prompt_state

    def _layer4_supports_tuple_input(self):
        if self.enc is None or not hasattr(self.enc, "layer4") or len(self.enc.layer4) == 0:
            return False

        first_block = self.enc.layer4[0]
        return bool(getattr(first_block, "dynamic", False))

    def _apply_visual_prompt_map(self, feat_map, stage_name):
        if self.visual_prompt_state is None or stage_name not in self.visual_prompt_state:
            return feat_map

        prompt = self.visual_prompt_state[stage_name].to(device=feat_map.device, dtype=feat_map.dtype)
        return feat_map + prompt.view(1, -1, 1, 1)

    def _apply_visual_prompt_vector(self, feat_vec, stage_name):
        if self.visual_prompt_state is None or stage_name not in self.visual_prompt_state:
            return feat_vec

        prompt = self.visual_prompt_state[stage_name].to(device=feat_vec.device, dtype=feat_vec.dtype)
        return feat_vec + prompt.view(1, -1)

    def forward(self, image):

        x = image
    
        batch_num, _, _, _ = x.shape
        
        
        gate_activations = []
        x = self.enc.relu1(self.enc.bn1(self.enc.conv1(x)))
        x = self.enc.relu2(self.enc.bn2(self.enc.conv2(x)))
        x = self.enc.relu3(self.enc.bn3(self.enc.conv3(x)))
        x = self.enc.avgpool(x)
        
        norm1 = torch.zeros(1, batch_num+1).to(x.device)
        norm2 = torch.zeros(1, batch_num+1).to(x.device)
        flops = torch.zeros(1, batch_num+2).to(x.device)
        
        x = self.enc.layer1(x)
        x  = self.enc.layer2(x)
        x = self.enc.layer3(x)
        x = self._apply_visual_prompt_map(x, "res4")
        return {"res4": x}


    def forward_l12(self, image):
        x = image
        x = self.enc.relu1(self.enc.bn1(self.enc.conv1(x)))
        x = self.enc.relu2(self.enc.bn2(self.enc.conv2(x)))
        x = self.enc.relu3(self.enc.bn3(self.enc.conv3(x)))
        x = self.enc.avgpool(x)
        
        x = self.enc.layer1(x)
        x = self.enc.layer2(x)  
       
        return x
     
    def forward_l3(self, x):
        x = self.enc.layer3(x)
        x = self._apply_visual_prompt_map(x, "res4")
        return {"res4": x}


    def output_shape(self):
        return {"res4": ShapeSpec(channels=1024, stride=16)}
    
#     def forward_res5(self,x):
#     def forward_res5(self, x, norm1, norm2, flops):
#         #detectron used last resnet layer for roi heads
#         x, norm1, norm2, flops = self.enc.layer4((x, norm1, norm2, flops))
# #         x = self.enc.layer4(x)
#         return x



#     def forward_res5(self, x, txt_emb, norm1, norm2, flops):
#         #detectron used last resnet layer for roi heads
#         x, txt_emb, norm1, norm2, flops = self.enc.layer4((x, txt_emb, norm1, norm2, flops))
#         return x
    # OD/modeling/backbone.py

    def forward_res5(self, x, txt_emb, norm1, norm2, flops):
        if txt_emb is None or not self._layer4_supports_tuple_input():
            x = self.enc.layer4(x)
            x = self._apply_visual_prompt_map(x, "res5")
            return x

        state = (x, txt_emb, norm1, norm2, flops)
        for block in self.enc.layer4:
            state = block(state)
        x, txt_emb, norm1, norm2, flops = state
        x = self._apply_visual_prompt_map(x, "res5")
        return x


    # def forward_res5(self, x, txt_emb, norm1, norm2, flops):
    #     # detectron uses last resnet layer for roi heads
    #     x = self.enc.layer4(x)   # 只把 x 送进视觉层
    #     return x                 # 保持原样返回 x（外部代码就是拿这个作为 box_features）

    # def forward_res5(self, x, txt_emb, norm1, norm2, flops):
    #     #detectron used last resnet layer for roi heads
    #     # Manually iterate through layer4 modules to handle tuple inputs/outputs correctly
    #     # nn.Sequential doesn't properly handle tuple inputs/outputs
    #     input_tuple = (x, txt_emb, norm1, norm2, flops)
    #     for module in self.enc.layer4:
    #         input_tuple = module(input_tuple)
    #     x, txt_emb, norm1, norm2, flops = input_tuple
    #     return x

    def attention_global_pool(self,input):
        x = input
        x = self.enc.attnpool(x)
        x = self._apply_visual_prompt_vector(x, "global")
        return x
    
    
