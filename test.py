import torch
import pandas as pd
from models.autism_net import AutismNet

model = AutismNet()
model.load_state_dict(torch.load("autism_model.pth"))

model.eval()

data = pd.read_csv("dataset/autism.csv")

sample = torch.FloatTensor(data.iloc[0][['A1','A2','A3','A4','A5']].values)

prediction = model(sample)

print("Prediction:", prediction.item())