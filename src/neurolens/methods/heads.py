"""Head-level readouts: attention patterns and per-head contributions to attn_out."""

from operator import attrgetter
import torch 

def o_proj(h, layer): 
    a = h.adapter