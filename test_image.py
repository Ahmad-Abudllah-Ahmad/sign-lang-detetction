import torch
import torchvision
from torchvision import transforms
from PIL import Image
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load classes
from torchvision.datasets import ImageFolder
dummy = ImageFolder("dataset")
classes = dummy.classes

# Load model
model = torchvision.models.vit_b_16(pretrained=False)
model.heads.head = nn.Linear(model.heads.head.in_features, len(classes))
model.load_state_dict(torch.load("model/vit_asl_letters_numbers.pth", map_location=device))
model.eval().to(device)

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

img = Image.open("dataset/A/image_1681446027.280327.jpg").convert("RGB")
img = transform(img).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(img)
    pred = torch.argmax(output, dim=1).item()

print("Predicted Sign:", classes[pred])
