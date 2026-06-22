import torch
import torchvision
from torchvision import datasets, transforms
from torch import nn, optim
from tqdm import tqdm
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transform for ViT
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Dataset
dataset = datasets.ImageFolder("dataset", transform=transform)
num_classes = len(dataset.classes)

train_loader = torch.utils.data.DataLoader(
    dataset, batch_size=16, shuffle=True
)

print("Classes:", dataset.classes)

# Load pretrained ViT
model = torchvision.models.vit_b_16(pretrained=True)
model.heads.head = nn.Linear(
    model.heads.head.in_features, num_classes
)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# Training
epochs = 5
for epoch in range(epochs):
    model.train()
    running_loss = 0

    for images, labels in tqdm(train_loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss:.4f}")

# Save model
os.makedirs("model", exist_ok=True)
torch.save(model.state_dict(), "model/vit_asl_letters_numbers.pth")
print("✅ Model training completed & saved")
