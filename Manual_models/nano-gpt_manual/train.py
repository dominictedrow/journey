import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib as plt
import matplotlib.pyplot as plt
from dataclasses import dataclass


device = 'cuda' if torch.cuda.is_available() else 'cpu'

mask = torch.zeros(256,256, dtype=bool, device=device)
for i in range(256):
    mask[:i, i] = True


#Config: This is really cool since you can basically define all hyperparameters for any model in one place. Could probably work
#for something else. @dataclass creates the constructor automatically so you can just list the attributes.
@dataclass
class GPTConfig:
    vocab_size: int = 50304
    block_size: int = 256     # context length (max sequence length)
    embd: int = 384
    n_head: int = 8
    n_layer: int = 6
    hidden_dim: int = 1024
    batch_size: int = 32
    max_iters: int = 5000
    dropout: float = 0.01


cfg = GPTConfig()


def batch(file_path, cfg):
    #Load in Data from the filepath
    data = np.memmap(file_path, dtype=np.uint16, mode='r')
    chunk = cfg.block_size
    batch_size = cfg.batch_size

    #Randomly Generate Starting Indexes
    ix = torch.randint(low = 0, high = (len(data)-chunk-1), size = (batch_size,))
    
    x = torch.stack([torch.from_numpy(data[i:i+chunk].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i+1:i+1+chunk].astype(np.int64)) for i in ix])

    return x, y



#Feed Forward Layer:
class Feed(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.layer1 = nn.Linear(cfg.embd, cfg.hidden_dim)
        self.layer2 =  nn.Linear(cfg.hidden_dim, cfg.embd)
    

    def forward(self,x):
        x = torch.relu(self.layer1(x))
        return self.layer2(x)


#MutliHeaded Attention Layer definition:
class AttentionBlock(nn.Module):
    def __init__(self, cfg): 
        super().__init__()
        self.layern1 = nn.LayerNorm(cfg.embd) #Creates a LayerNorm layer
        self.layern2 = nn.LayerNorm(cfg.embd) #Creates a LayerNorm layer
        self.attention = nn.MultiheadAttention(embed_dim=cfg.embd, dropout = cfg.dropout, num_heads= cfg.n_head, batch_first=True)
        self.linear = Feed(cfg)
        
        
    def forward(self, x):  
        #residual connections should add the previous output instead of og input
        x = self.layern1(x + self.attention(x,x,x, need_weights = False, attn_mask = mask)[0]) #Attention block returns weights for some reason
        x = self.layern2(x + self.linear(x))
        return x




def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.001)
        elif isinstance(m, nn.Embedding):
            nn.init.kaiming_normal_(m.weight)
        elif isinstance(m, nn.MultiheadAttention):
            nn.init.kaiming_normal_(m.in_proj_weight)

class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.embd) #Creates a token embedding layer
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.embd) #Creates a positional embedding layer
        self.blocks = nn.ModuleList([AttentionBlock(cfg) for _ in range(cfg.n_layer)])
        self.linear = nn.Linear(cfg.embd, cfg.vocab_size,)


    def forward(self,x):
        pos = [i for i in range(x.size(1))]
        x = self.pos_emb(torch.tensor(pos, device = x.device)) + self.token_emb(x)
        for i in self.blocks:
            x = i(x)
        x = self.linear(x)
        return x
    


#Initialize Optimizers and Model
model = Model(cfg)
model.to(device)
model.apply(init_weights)
optimizer = optim.AdamW(model.parameters(), lr = 0.001, betas=(0.9, 0.999), weight_decay=0.001)
loss_function = torch.nn.CrossEntropyLoss()


#Training Loop
for i in range(cfg.max_iters):
    #Create input and target tensors
    train_input, train_targets = batch('train.bin', cfg)
    val_input, val_targets = batch('val.bin', cfg)

    #Move them to 5070
    train_input, train_targets = train_input.to(device), train_targets.to(device)
    val_input, val_targets = val_input.to(device), val_targets.to(device)

    out_train = model(train_input)
    optimizer.zero_grad(set_to_none=True)

    loss_train = loss_function(out_train.view(-1, out_train.size(-1)), train_targets.view(-1))
    loss_train.backward()

    optimizer.step()
    with torch.no_grad():
        out_val = model(val_input)
        loss_val = loss_function(out_val.view(-1, out_val.size(-1)), val_targets.view(-1))
    
    print("Batch completed! Train loss was: " + str(loss_train.item()) + "And val loss was: " + str(loss_val.item()))



'''

TO DO LIST:

- Graphing function
- Inference Loop?

'''







