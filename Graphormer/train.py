import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib as plt
import matplotlib.pyplot as plt
from dataclasses import dataclass


device = 'cuda' if torch.cuda.is_available() else 'cpu'

@dataclass
class ModelConfig:
    batch_size: int = 256
    epoch: int = 100
    n_layers: int = 10
    n_heads: int = 8
    c_window: int = 1024
    emb_dim: int = 512
    max_steps: int = 10000
    lr: float = 0.0001
    decay: float = 0.99
    dropout: float = 0.01
    mask: bool = False
    inference: bool = False
    #Probably others in here I will add later

cfg = ModelConfig()










