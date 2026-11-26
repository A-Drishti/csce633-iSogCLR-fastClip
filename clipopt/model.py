"""CLIP model fixed by the project: timm ResNet-50 (ImageNet-pretrained) + HF DistilBERT."""
import math

import timm
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel


class CLIP(nn.Module):
    def __init__(self, image_encoder="resnet50", text_encoder="distilbert-base-uncased", embed_dim=256,
                 pretrained=True, tau_init=0.01, learnable_global_tau=False):
        super().__init__()
        self.visual_encoder = timm.create_model(image_encoder, pretrained=pretrained, num_classes=0)
        self.text_encoder = AutoModel.from_pretrained(text_encoder)
        self.vision_proj = nn.Linear(self.visual_encoder.num_features, embed_dim)
        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, embed_dim)
        # log(1/tau). Only trained for losses with a learnable *global* temperature
        # (CLIP w/ learnable temp, FastCLIP-v3). iSogCLR / FastCLIP-v2 keep per-sample taus in the loss.
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / tau_init)), requires_grad=learnable_global_tau)

    def encode_image(self, image):
        return F.normalize(self.vision_proj(self.visual_encoder(image)), dim=-1)

    def encode_text(self, input_ids, attention_mask):
        out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        return F.normalize(self.text_proj(out.last_hidden_state[:, 0, :]), dim=-1)

    def forward(self, image, input_ids, attention_mask):
        return self.encode_image(image), self.encode_text(input_ids, attention_mask)

    def clamp_logit_scale(self, tau_min=0.01, tau_max=1.0):
        with torch.no_grad():
            self.logit_scale.clamp_(math.log(1.0 / tau_max), math.log(1.0 / tau_min))
