import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from models.autism_net import AutismNet

# Load dataset
data = pd.read_csv("dataset/autism.csv")

# Convert YES/NO to 1/0
data['Class/ASD'] = data['Class/ASD'].map({'YES':1, 'NO':0})

# Select features
X = data[['A1_Score','A2_Score','A3_Score','A4_Score','A5_Score']].values

# Target column
y = data['Class/ASD'].values

# Convert to tensor
X = torch.FloatTensor(X)
y = torch.FloatTensor(y).view(-1,1)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = AutismNet()

criterion = torch.nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Train model
epochs = 100

for epoch in range(epochs):

    outputs = model(X_train)

    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item()}")

# Save model
torch.save(model.state_dict(), "autism_model.pth")

print("Model trained successfully")