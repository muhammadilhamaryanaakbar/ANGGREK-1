# 3_train_fomo.py
import os, torch, random, numpy as np
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import torch.nn as nn

# ============================================================
# KONFIGURASI & REPRODUCIBILITY
# ============================================================
torch.manual_seed(42); random.seed(42); np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Buat folder output otomatis
os.makedirs("./models", exist_ok=True)
os.makedirs("./hasil", exist_ok=True)

# ============================================================
# DATA PIPELINE (Input 96x96 untuk FOMO)
# ============================================================
train_transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
test_transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_ds = datasets.ImageFolder("./dataset/train", transform=train_transform)
test_ds  = datasets.ImageFolder("./dataset/test",  transform=test_transform)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True,  num_workers=0, drop_last=False)
test_loader  = DataLoader(test_ds,  batch_size=16, shuffle=False, num_workers=0, drop_last=False)

# ============================================================
# ARSITEKTUR FOMO
# Backbone: MobileNetV2 Pretrained (weights='DEFAULT') -> features only
# Head: AdaptiveAvgPool2d(12,12) -> Conv2d(1280, 2, kernel_size=1)
# Output: [B, 2, 12, 12] (Logits Spasial)
# ============================================================
class FOMOModel(nn.Module):
    def __init__(self, num_classes=2, grid_size=12):
        super().__init__()
        self.grid_size = grid_size
        self.num_classes = num_classes
        
        # 1. Backbone Pretrained
        backbone = models.mobilenet_v2(weights='DEFAULT')
        self.backbone = backbone.features  # Output stride 32 -> 96/32 = 3x3 initially
        
        # 2. Spatial Pooling paksa ke Grid 12x12
        self.spatial_pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))
        
        # 3. Detection Head (1x1 Conv)
        # MobileNetV2 last channel = 1280
        self.grid_head = nn.Conv2d(in_channels=1280, out_channels=num_classes, kernel_size=1)

    def forward(self, x):
        x = self.backbone(x)          # [B, 1280, H, W]
        x = self.spatial_pool(x)      # [B, 1280, 12, 12]
        x = self.grid_head(x)         # [B, 2, 12, 12]  <-- LOGITS SPASIAL
        return x

model = FOMOModel(num_classes=2, grid_size=12).to(device)

# ============================================================
# LOSS & OPTIMIZER
# CrossEntropyLoss menerima Input [B, C, H, W] dan Target [B, H, W]
# ============================================================
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)

# ============================================================
# TRAINING LOOP
# ============================================================
best_acc = 0.0
EPOCHS = 20
GRID = 12
WEIGHT_PATH = "./models/fomo_anggrek.pth"

print(f"🚀 Training FOMO-style (Grid {GRID}x{GRID}) | Device: {device}")
print(f"   Backbone: MobileNetV2 (Pretrained weights='DEFAULT')")
print(f"   Loss: Spatial CrossEntropy (Weak Supervision)")
print(f"   Save Path: {WEIGHT_PATH}\n")

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    
    for imgs, labels in train_loader:
        imgs = imgs.to(device)
        labels = labels.to(device)  # Shape: [B]
        B = imgs.size(0)

        optimizer.zero_grad()
        
        # Forward: Logits Spasial [B, 2, 12, 12]
        logits_grid = model(imgs)
        
        # ======================================================
        # WEAK SUPERVISION TARGET GENERATION
        # Expand Label Gambar [B] -> Grid Label [B, 12, 12]
        # ======================================================
        target_grid = labels.view(B, 1, 1).expand(-1, GRID, GRID).long()
        
        # Loss per-pixel/grid
        loss = criterion(logits_grid, target_grid)
        
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    # ---------- Validasi (Image Level Accuracy via Max Pool Aggregation) ----------
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            
            logits_grid = model(imgs)                 # [B, 2, 12, 12]
            logits_image = torch.amax(logits_grid, dim=(2, 3)) # Global Max Pool -> [B, 2]
            
            _, preds = torch.max(logits_image, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
            
    val_acc = correct / total
    scheduler.step(val_acc)

    # Save Best Model
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), WEIGHT_PATH)
        status = "💾 BEST MODEL SAVED"
    else:
        status = ""
        
    print(f"Epoch {epoch+1:02d}/{EPOCHS} | Loss: {train_loss/len(train_loader):.4f} | Val Acc: {val_acc:.4f} | Best: {best_acc:.4f} {status}")

print(f"\n✅ Training Selesai.")
print(f"   Best Validation Accuracy: {best_acc:.4f}")
print(f"   Model saved to: {WEIGHT_PATH}")