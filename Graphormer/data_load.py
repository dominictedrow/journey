import numpy as np
import torch
import matplotlib as plt
import matplotlib.pyplot as plt
import pandas as pd
from model import ModelConfig
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import Draw
from rdkit.Chem import AllChem
from rdkit import DataStructs
from rdkit.Chem import AllChem

cfg = ModelConfig()

#Get targets from << identifier
def GetTarget(df):
    X = torch.zeros(size = (df.size()[0]))
    Y = torch.zeros(size = (df.size()[0]))
    for i in range(df.size()[0]):
        index = df[i][2].find(">>")
        X[i] = df[i][2][:index]
        Y[i] = df[i][2][index+2:]
    return X, Y


def MatrixGen(df):
    #Create Tensor for holding node feature matrices, edge feature matrices, connection matrices, and shortest path matrices
    graphs = torch.zeros((df.size()[0],  3))
    #Convert to mol objects
    for i in range(df.size()[0]):
        df[i] = Chem.MolFromSmiles(df[i])
    #Get node features
    for i in range(df.size()[0]):
        mol = df[i]
        nodes = torch.zeros(mol.GetNumAtoms(),8) 
        for x in range(mol.GetNumAtoms()):
            atom = mol.GetAtomWithIdx(i)
            nodes[x][0] = atom.GetAtomicNum()
            nodes[x][1] = atom.GetDegree()
            nodes[x][2] = atom.GetFormalCharge()
            nodes[x][3] = atom.GetTotalNumHs()
            nodes[x][4] = int(atom.GetChiralTag())
            nodes[x][5] = int(atom.GetHybirdixation())
            nodes[x][6] = int(atom.GetIsAromatic())
            nodes[x][7] = int(atom.IsInRing())
        graphs[i][0] = nodes
    #Get edge features
    for i in range(df.size()[0]):
        mol = df[i]
        edge = torch.zeros(mol.GetNumAtoms(), mol.GetNumAtoms()) 
        for x in range(edge.size()[0]):
            for y in range(edge.size()[1]):
                bond = mol.GetBondBetweenAtoms(x,y)
                if bond is None:
                    edge[x][y] = 0
                else:  
                    bond_matrix = torch.zeros(4)
                    bond_matrix[0] = bond.GetBondType()
                    bond_matrix[1] = int(bond.GetStereo())
                    bond_matrix[2] = int(bond.GetIsConjugated())
                    bond_matrix[3] = int(bond.IsInRing())
                    edge[x][y] = bond_matrix
        graphs[i][1] = edge
    #Get shortest path matrix
    for i in range(df.size()[0]):
        mol = df[i]
        path = torch.zeros(mol.GetNumAtoms(), mol.GetNumAtoms())
        for start in range(mol.GetNumAtoms()):
            for end in range(mol.GetNumAtoms()):
                if start != end:
                    path[start][end] = Chem.GetShortestPath(mol, start, end)
        graphs[i][2] = path
    for i in range(df.size()[0]):
        graphs[i][2] = Chem.GetDistanceMatrix(df[i])
    return graphs

def batch(cfg, x, y, seed = 0):
    g = torch.Generator()
    g.manual_seed(seed)
    indices = torch.randperm(x.size()[0], generator = g)
    batched_x = x[indices]
    batched_y = y[indices]
    batched_x = torch.hstack([x[i:i+cfg.batch_size] for i in range(0, x.size()[0]-(x.size()[0]%cfg.batch_size), cfg.batch_size)])
    batched_x = torch.hstack([y[i:i+cfg.batch_size] for i in range(0, y.size()[0]-(y.size()[0]%cfg.batch_size), cfg.batch_size)])
    return batched_x, batched_y


def preprocess(cfg):
    if cfg.inference:
        test = torch.tensor(pd.read_csv('C:/Users/blazi/AI_projects/emolecules/Graphormer/data/USPTO-50K/test.csv'))
        X, Y = GetTarget(test)
        X = MatrixGen(X)
        X, Y = batch(cfg, X, Y)
        return X, Y
    else:
        train = torch.tensor(pd.read_csv('C:/Users/blazi/AI_projects/emolecules/Graphormer/data/USPTO-50K/test.csv'))
        val = torch.tensor(pd.read_csv('C:/Users/blazi/AI_projects/emolecules/Graphormer/data/USPTO-50K/test.csv'))
        tX, tY = GetTarget(train)
        vX, vY = GetTarget(val)
        tX = MatrixGen(tX)
        vY = MatrixGen(vX)
        tX, tY, = batch(cfg, tX, tY)
        vX, vY, = batch(cfg, vX, vY)
        return tX, tY, vX, vY

'''
Windows data loading file paths:
test = torch.tensor(pd.read_csv('C:/Users/blazi/AI_projects/emolecules/Graphormer/data/USPTO-50K/test.csv'))
train = torch.tensor(pd.read_csv('C:/Users/blazi/AI_projects/emolecules/Graphormer/data/USPTO-50K/test.csv'))
val = torch.tensor(pd.read_csv('C:/Users/blazi/AI_projects/emolecules/Graphormer/data/USPTO-50K/test.csv'))
'''












