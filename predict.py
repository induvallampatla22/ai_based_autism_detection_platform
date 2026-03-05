import torch
from models.autism_net import AutismNet

model = AutismNet()
model.load_state_dict(torch.load("autism_model.pth"))

model.eval()

input_data = torch.FloatTensor([1,0,1,1,0])

prediction = model(input_data)

if prediction.item() > 0.5:
    print("Autism Risk Detected")
else:
    print("No Autism Risk")