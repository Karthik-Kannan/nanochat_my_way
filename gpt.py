import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass

# Defaults for the 
@dataclass
class GPTConfig:
    n_embed = 768 # C
    sequence_len  = 2048 # T 
    vocab_size = 50257 # Using the GPT-2 vocab size
    n_head = 6
    n_kv_head = 6 # What is this used for 
    n_layer =6


