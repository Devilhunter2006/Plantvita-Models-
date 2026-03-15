import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights
from PIL import Image

MODEL_PATH = "Money Plant.pth"
FOLDER_PATH = "Unhealthy"  # Change folder here

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Load Checkpoint ----
checkpoint = torch.load(MODEL_PATH, map_location=device)
classes = checkpoint["classes"]

# ---- Build Model (Same as Training) ----
model = models.resnet18(weights=ResNet18_Weights.DEFAULT)

model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features, len(classes))
)

model.load_state_dict(checkpoint["model_state"])
model.to(device)
model.eval()

# ---- Transform (No Augmentation in Testing) ----
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

results = {}
total_images = 0

folder_name = os.path.basename(FOLDER_PATH)

print(f"\n🔍 Checking Folder: {folder_name}\n")
print("🖼 Image-wise Predictions:\n")

for file in os.listdir(FOLDER_PATH):
    if file.lower().endswith((".jpg", ".png", ".jpeg")):
        total_images += 1
        img_path = os.path.join(FOLDER_PATH, file)

        image = Image.open(img_path).convert("RGB")
        image = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image)
            probs = torch.softmax(output, dim=1)
            confidence, predicted = torch.max(probs, 1)

        label = classes[predicted.item()]
        conf = confidence.item() * 100

        print(f"{file} → {label} ({conf:.2f}%)")

        results[label] = results.get(label, 0) + 1

# ---- Summary ----
print("\n📊 Summary:\n")

print(f"Total Images: {total_images}")

correct_count = results.get(folder_name, 0)

if total_images > 0:
    percentage = (correct_count / total_images) * 100
else:
    percentage = 0

print(f"Predicted as {folder_name}: {correct_count}")
print(f"{folder_name} Percentage: {percentage:.2f}%\n")

print("Detailed Breakdown:")
for cls in classes:
    print(f"{cls}: {results.get(cls,0)}")