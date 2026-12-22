import numpy as np
import torch
import matplotlib as plt
import matplotlib.pyplot as plt
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import Draw
from rdkit.Chem import AllChem
from rdkit import DataStructs
from rdkit.Chem import AllChem

train = torch.tensor(pd.read_csv('C:/Users/blazi/AI_projects/emolecules/Graphormer/data/USPTO-50K/test.csv'))
val = torch.tensor(pd.read_csv('C:/Users/blazi/AI_projects/emolecules/Graphormer/data/USPTO-50K/test.csv'))
test = torch.tensor(pd.read_csv('C:/Users/blazi/AI_projects/emolecules/Graphormer/data/USPTO-50K/test.csv'))


#Get targets from << identifier
def GetTarget(df):
    X = torch.zeros(size = (df.size()[0]))
    Y = torch.zeros(size = (df.size()[0]))
    for i in range(df.size()[0]):
        index = df[i][2].find(">>")
        X[i] = df[i][2][:index]
        Y[i] = df[i][2][index+2:]
    return X, Y

trainX, trainY = GetTarget(train)
valX, valY = GetTarget(val)
testX, testY = GetTarget(test)

def MatrixGen(df):
    graphs = torch.zeros((df.size()[0],2))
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
        edges = torch.zeros(mol.GetNumBonds(),4) 
        for x in range(mol.GetNumBonds()):
            bond = mol.GetBondWithIdx(i)
            edges[x][0] = bond.GetBondType()
            edges[x][1] = int(bond.GetStereo())
            edges[x][2] = int(bond.GetIsConjugated())
            edges[x][3] = int(bond.IsInRing())
        graphs[i][1] = edges
    #Convert features into connection matrices
    











