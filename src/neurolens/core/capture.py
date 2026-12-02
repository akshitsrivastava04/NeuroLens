"""Capture activations and logits for the model during inference."""

import torch 
import torch.nn as nn 
from torch.export import Dim,  export 

class _logitsonly(nn.Module):
    """"A wrapper module to wrap an HF causal LM so the exported graph returns a plain tensor"""

    def __init__(self, model):
        super().__init__()
        self.model = model 

    def forward(self, input_ids, attention_mask):
        out = self.model(input_ids, attention_mask=attention_mask, use_cache=False)
        return out.logits 

def capture(model, input_ids, attention_mask, dynamic_seq=False):
    """Capture activations and logits for the model during inference."""

    model.eval()
    shapes = None
    if dynamic_seq:
        shapes = {
            "input_ids": {1: Dim.DYNAMIC},
            "attention_mask": {1: Dim.DYNAMIC},
        }
    return export(_logitsonly(model), args=(input_ids, attention_mask), dynamic_shapes=shapes)