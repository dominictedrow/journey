import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import pandas as pd
import matplotlib as plt
import matplotlib.pyplot as plt
from dataclasses import dataclass
from data_load import preprocess


device = 'cuda' if torch.cuda.is_available() else 'cpu'

@dataclass
class ModelConfig:
    batch_size: int = 256
    epoch: int = 100
    n_layers: int = 10
    n_heads: int = 8
    embd: int = 512
    max_steps: int = 10000
    lr: float = 0.0001
    context: int = 150
    decay: float = 0.99
    dropout: float = 0.01
    inference: bool = False
    project_d: int = 1024
    edged: int = 64
    fdim: int = 4096
    connect_val: float = -1.0
    n_paths = 1000
    #Probably others in here I will add later

cfg = ModelConfig()

class GraphAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.qw = nn.Linear(cfg.embd, cfg.embd)
        self.kw = nn.Linear(cfg.embd, cfg.embd)
        self.vw = nn.Linear(cfg.embd, cfg.embd)
        self.edge = nn.Embedding(cfg.edged, cfg.project_d)
        self.central = nn.Embedding(8, cfg.embd) 
        self.space = nn.Embedding(cfg.n_paths, cfg.n_heads)
    
    def SpaceEncode(self, x):
        b = self.space(x)
        b = torch.where(b!=1, b, cfg.connect_val)
        return b
    def CentralDegree(self, x):
        x = x + self.central(x)
        return x
    def EdgeEncoding(self, x):   
        c = self.edge(x)
        return c
    def forward(self, x):
        h = x + self.CentralDegree(x[0][1]) #This indexes into the first matrix which is the node feature and then gets the degree row
        Q = self.qw(h)
        K = self.kw(h)
        V = self.vw(h)
        h = (torch.matmul(Q,torch.transpose(K)))/(torch.sqrt(cfg.n_heads))
        h = h + self.EdgeEncoding(x) + self.SpaceEncode(x[2])
        h = F.softmax(h, dim=1)
        return torch.matmul(h, torch.transpose(V)), K, V


class GBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.embd, cfg.embd)
        self.norm2 = nn.LayerNorm(cfg.embd, cfg.embd)
        self.feed1 = nn.Linear(cfg.embd, cfg.fdim)
        self.feed2 = nn.Linear(cfg.fdim, cfg.embd)
        self.attention = GraphAttention(cfg)
    def forward(self, x):
        h = self.norm1(x)
        h, K, V = self.attention(h)
        h = self.norm2(h)
        h = F.relu(self.feed1(h))
        h = self.feed2(h)
        return h



if cfg.inference:
    testX, testY = preprocess(cfg)
else:
    trainX, trainY, valX, valY = preprocess(cfg)



class Graphormer(nn.Module):
    def __init__(self, cfg):
        super().__init__()


'''
TO-DO LIST:
-Disect Attention down and create custom Graphormer attention block
-Figure out how to make multi-head
-Figure out how to manually add dropout rate
-Complete Encoder
-Build out decoder that should output 2 smile strings based on the input string
-Build inference engine
'''