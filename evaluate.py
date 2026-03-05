import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from models.train_cnn import AutismCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor()
])

test_dataset = datasets.ImageFolder("dataset/test", transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

model = AutismCNN().to(device)
model.load_state_dict(torch.load("cnn_autism_model.pth", map_location=device))
model.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.float().view(-1,1).to(device)

        outputs = model(images)

        predicted = (outputs > 0.5).float()

        correct += (predicted == labels).sum().item()
        total += labels.size(0)

accuracy = (correct / total) * 100

print("Model Test Accuracy:", accuracy,"%")