import os
import kagglehub
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from PIL import Image
import timm

# ============================================================
# 2️⃣ Download Dataset
# ============================================================
dataset_path = "./Dataset"
print("✅ Dataset downloaded at:", dataset_path)

data_dir = os.path.join(dataset_path, "Dataset") if os.path.exists(os.path.join(dataset_path, "Dataset")) else dataset_path

# ============================================================
# 3️⃣ Device Setup
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("✅ Using device:", device)

# ============================================================
# 4️⃣ Data Augmentation & Loading
# ============================================================
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(25),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

full_dataset = datasets.ImageFolder(data_dir, transform=train_transform)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_ds, val_ds = random_split(full_dataset, [train_size, val_size])
val_ds.dataset.transform = val_transform

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

class_names = full_dataset.classes
num_classes = len(class_names)
print(f"✅ Number of classes: {num_classes}")

# ============================================================
# 5️⃣ Model Setup: ConvNeXt V2-Tiny
# ============================================================
print("🚀 Initializing ConvNeXt V2-Tiny...")

model = timm.create_model("convnextv2_tiny", pretrained=True, num_classes=num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()

# Stage 1: train classifier head only
for param in model.parameters():
    param.requires_grad = False
for param in model.head.parameters():
    param.requires_grad = True

optimizer = optim.Adam(model.head.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

num_epochs_stage1 = 5
num_epochs_stage2 = 5
best_val_acc = 0.0

# ============================================================
# 6️⃣ Training Loop
# ============================================================
for epoch in range(num_epochs_stage1 + num_epochs_stage2):
    if epoch == num_epochs_stage1:
        print("🔓 Unfreezing entire model for fine-tuning...")
        for param in model.parameters():
            param.requires_grad = True
        optimizer = optim.Adam(model.parameters(), lr=1e-4)

    model.train()
    running_loss, running_corrects = 0.0, 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels)

    epoch_loss = running_loss / len(train_ds)
    epoch_acc = running_corrects.double() / len(train_ds)

    # Validation
    model.eval()
    val_corrects = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            val_corrects += torch.sum(preds == labels)

    val_acc = val_corrects.double() / len(val_ds)
    print(f"📦 Epoch {epoch+1}/{num_epochs_stage1+num_epochs_stage2} | "
          f"Train Acc: {epoch_acc:.4f} | Val Acc: {val_acc:.4f}")

    scheduler.step(val_acc)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "best_convnextv2_tiny.pth")
        print("✅ Saved new best model!")

print(f"🏁 Training complete! ✅ Best validation accuracy: {best_val_acc:.4f}")

# ============================================================
# 7️⃣ Save & Download Final Full Model
# ============================================================
final_model_path = "best_convnextv2_tiny_full.pth"

torch.save(model, final_model_path)
print(f"✅ Full model saved at: {final_model_path}")
