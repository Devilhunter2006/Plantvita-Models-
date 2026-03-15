import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torchvision.models import ResNet18_Weights
from torch.utils.data import random_split, DataLoader

DATA_DIR = "Dataset"
MODEL_SAVE_PATH = "MoneyPlant.pth"

BATCH_SIZE = 8
EPOCHS = 30 
LR = 0.0005
VAL_SPLIT = 0.3   # 30% validation for small dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Reproducible split
torch.manual_seed(42)

# ---- Augmentation ----
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

dataset = datasets.ImageFolder(DATA_DIR, transform=transform)

total_images = len(dataset)
val_size = int(VAL_SPLIT * total_images)
train_size = total_images - val_size

train_data, val_data = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)

classes = dataset.classes

print("Classes:", classes)
print(f"Total Images: {total_images}")
print(f"Training Images: {train_size}")
print(f"Validation Images: {val_size}")

# ---- Model ----
model = models.resnet18(weights=ResNet18_Weights.DEFAULT)

# Freeze layers except deeper ones
for name, param in model.named_parameters():
    if "layer3" in name or "layer4" in name or "fc" in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features, len(classes))
)

model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR
)

best_acc = 0

# ---- Training ----
for epoch in range(EPOCHS):

    model.train()
    running_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)

        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_acc = 100 * correct / total
    avg_loss = running_loss / len(train_loader)

    # ---- Validation ----
    model.eval()

    correct_val = 0
    total_val = 0

    with torch.no_grad():
        for images, labels in val_loader:

            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs,1)

            correct_val += (preds == labels).sum().item()
            total_val += labels.size(0)

    val_acc = 100 * correct_val / total_val

    print(f"Epoch {epoch+1}/{EPOCHS} | "
          f"Loss:{avg_loss:.4f} | "
          f"Train:{train_acc:.2f}% | "
          f"Val:{val_acc:.2f}%")

    if val_acc > best_acc:

        best_acc = val_acc

        torch.save({
            "model_state": model.state_dict(),
            "classes": classes
        }, MODEL_SAVE_PATH)

        print("✅ Saved Best Model")

print("🔥 Training Complete")
print(f"Best Validation Accuracy: {best_acc:.2f}%")