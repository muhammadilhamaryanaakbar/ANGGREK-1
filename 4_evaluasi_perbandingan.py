# 4_evaluasi_perbandingan.py
import os, torch, numpy as np, csv
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix

# ============================================================
# SETUP & PATH CHECK
# ============================================================
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("./hasil", exist_ok=True)

MOBILENET_WEIGHT = "./models/mobilenetv2_anggrek.pth"
FOMO_WEIGHT      = "./models/fomo_anggrek.pth"

# Cek keberadaan file weight sebelum lanjut
for f, name in [(MOBILENET_WEIGHT, "MobileNetV2"), (FOMO_WEIGHT, "FOMO")]:
    if not os.path.exists(f):
        raise FileNotFoundError(f"❌ {name} weight tidak ditemukan di '{f}'. Jalankan training dulu.")

# ============================================================
# TRANSFORM (Beduk resolusi: MobileNet 224, FOMO 96)
# ============================================================
tf_224 = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
tf_96 = transforms.Compose([
    transforms.Resize((96, 96)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_ds_224 = datasets.ImageFolder("./dataset/test", transform=tf_224)
test_ds_96  = datasets.ImageFolder("./dataset/test", transform=tf_96)
loader_224 = DataLoader(test_ds_224, batch_size=16, shuffle=False)
loader_96  = DataLoader(test_ds_96,  batch_size=16, shuffle=False)

# ============================================================
# MODEL DEFINITIONS (Harus identik dengan training)
# ============================================================
# --- MobileNetV2 Standard ---
def get_mobilenet():
    m = models.mobilenet_v2(weights=None) # Arsitektur kosong, bobot di-load manual
    m.classifier[1] = nn.Linear(1280, 2)
    return m

# --- FOMO Model ---
class FOMOModel(nn.Module):
    def __init__(self, num_classes=2, grid_size=12):
        super().__init__()
        self.grid_size = grid_size
        backbone = models.mobilenet_v2(weights=None)
        self.backbone = backbone.features
        self.spatial_pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))
        self.grid_head = nn.Conv2d(1280, num_classes, 1)

    def forward(self, x):
        x = self.backbone(x)
        x = self.spatial_pool(x)
        x = self.grid_head(x) # [B, 2, 12, 12]
        return x

# ============================================================
# LOAD WEIGHTS
# ============================================================
print("📥 Memuat bobot model...")
mobilenet = get_mobilenet().to(device)
mobilenet.load_state_dict(torch.load(MOBILENET_WEIGHT, map_location=device))
mobilenet.eval()

fomo = FOMOModel(num_classes=2, grid_size=12).to(device)
fomo.load_state_dict(torch.load(FOMO_WEIGHT, map_location=device))
fomo.eval()

print("✅ Bobot berhasil dimuat. Memulai evaluasi...\n")

# ============================================================
# EVALUATION FUNCTIONS
# ============================================================
@torch.no_grad()
def eval_mobilenet(model, loader):
    preds, trues = [], []
    for imgs, labels in loader:
        imgs = imgs.to(device)
        out = model(imgs)               # [B, 2]
        preds.extend(torch.argmax(out, 1).cpu().numpy())
        trues.extend(labels.numpy())
    return trues, preds

@torch.no_grad()
def eval_fomo(model, loader):
    preds, trues = [], []
    for imgs, labels in loader:
        imgs = imgs.to(device)
        logits_grid = model(imgs)                   # [B, 2, 12, 12]
        logits_img  = torch.amax(logits_grid, dim=(2,3)) # [B, 2] -> Max Pool Aggregation
        preds.extend(torch.argmax(logits_img, 1).cpu().numpy())
        trues.extend(labels.numpy())
    return trues, preds

def get_metrics(y_true, y_pred):
    return (
        accuracy_score(y_true, y_pred),
        recall_score(y_true, y_pred, average='macro', zero_division=0),
        f1_score(y_true, y_pred, average='macro', zero_division=0)
    )

# ============================================================
# RUN EVALUATION
# ============================================================
print("📊 MobileNetV2 (224x224)...")
yt_m, yp_m = eval_mobilenet(mobilenet, loader_224)
acc_m, rec_m, f1_m = get_metrics(yt_m, yp_m)

print("📊 FOMO (96x96 -> Grid 12x12 -> MaxPool)...")
yt_f, yp_f = eval_fomo(fomo, loader_96)
acc_f, rec_f, f1_f = get_metrics(yt_f, yp_f)

# ============================================================
# PLOTTING HELPERS (Pure Matplotlib, No Seaborn)
# ============================================================
def plot_cm(cm, classes, title, fname, cmap='Blues'):
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap=cmap)
    plt.colorbar(im, ax=ax)
    ticks = np.arange(len(classes))
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels(classes); ax.set_yticklabels(classes)
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black')
    ax.set_title(title); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()

classes = ['Sehat', 'Fusarium']
cm_m = confusion_matrix(yt_m, yp_m)
cm_f = confusion_matrix(yt_f, yp_f)

# Individual CM
plot_cm(cm_m, classes, 'Confusion Matrix - MobileNetV2', './hasil/cm_mobilenetv2.png', 'Blues')
plot_cm(cm_f, classes, 'Confusion Matrix - FOMO', './hasil/cm_fomo.png', 'Oranges')

# Combined CM
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, cm, title, cmap in zip(axs, [cm_m, cm_f], ['MobileNetV2', 'FOMO'], ['Blues', 'Oranges']):
    im = ax.imshow(cm, cmap=cmap)
    fig.colorbar(im, ax=ax)
    ticks = np.arange(len(classes))
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels(classes); ax.set_yticklabels(classes)
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black')
    ax.set_title(title); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
plt.tight_layout()
plt.savefig('./hasil/cm_perbandingan.png', dpi=150)
plt.close()

# Bar Chart Comparison
metrics = ['Accuracy', 'Recall', 'F1-Score']
vals_m = [acc_m, rec_m, f1_m]
vals_f = [acc_f, rec_f, f1_f]
x = np.arange(len(metrics)); w = 0.35
fig, ax = plt.subplots(figsize=(8, 6))
b1 = ax.bar(x - w/2, vals_m, w, label='MobileNetV2', color='#1f77b4')
b2 = ax.bar(x + w/2, vals_f, w, label='FOMO', color='#ff7f0e')
ax.set_ylabel('Score'); ax.set_title('Perbandingan Metrik Model'); ax.set_xticks(x); ax.set_xticklabels(metrics)
ax.legend(); ax.set_ylim(0, 1.1)
for b in b1: ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01, f'{b.get_height():.2f}', ha='center')
for b in b2: ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01, f'{b.get_height():.2f}', ha='center')
plt.tight_layout()
plt.savefig('./hasil/grafik_perbandingan.png', dpi=150)
plt.close()

# ============================================================
# SAVE ARTIFACTS (CSV via built-in csv, MD manual)
# ============================================================
# CSV
with open('./hasil/tabel_perbandingan.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(["Model", "Accuracy", "Recall", "F1-Score"])
    w.writerow(["MobileNetV2", f"{acc_m:.4f}", f"{rec_m:.4f}", f"{f1_m:.4f}"])
    w.writerow(["FOMO", f"{acc_f:.4f}", f"{rec_f:.4f}", f"{f1_f:.4f}"])

# Markdown
with open('./hasil/ringkasan_presentasi.md', 'w', encoding='utf-8') as f:
    f.write("# 📊 Ringkasan Perbandingan Model Deteksi Fusarium Oxysporum\n\n")
    f.write("## 🔍 Dataset\n- **Train**: 200 gambar (100 Sehat, 100 Fusarium)\n- **Test**: 100 gambar (50 Sehat, 50 Fusarium)\n\n")
    f.write("## 🏗️ Arsitektur\n")
    f.write("- **MobileNetV2**: Pretrained (DEFAULT), Input 224×224, Global Pool + FC.\n")
    f.write("- **FOMO**: MobileNetV2 Backbone (Pretrained) → AdaptivePool 12×12 → Conv1×1 (2 ch) → **Spatial Loss** (Weak Supervision). Inference: **MaxPool** spasial.\n\n")
    f.write("## 📈 Hasil Evaluasi (Test Set)\n")
    f.write("| Model | Accuracy | Recall (Macro) | F1-Score (Macro) |\n|:---|:---:|:---:|:---:|\n")
    f.write(f"| MobileNetV2 | {acc_m:.4f} | {rec_m:.4f} | {f1_m:.4f} |\n")
    f.write(f"| FOMO (Grid 12×12) | {acc_f:.4f} | {rec_f:.4f} | {f1_f:.4f} |\n\n")
    f.write("## 💡 Kesimpulan\n")
    if acc_m >= acc_f:
        f.write("MobileNetV2 klasifikasi global superior pada dataset kecil. FOMO spatial loss memerlukan data lebih banyak untuk konvergensi optimal.\n")
    else:
        f.write("FOMO menunjukkan keunggulan representasi spasial untuk deteksi penyakit lokal (layu daun).\n")
    f.write("\n---\n*Artefak generated without pandas/seaborn (AppLocker safe).*\n")

print("\n✅ Evaluasi Selesai. Artefak di ./hasil/:")
print("   - cm_mobilenetv2.png, cm_fomo.png, cm_perbandingan.png")
print("   - grafik_perbandingan.png")
print("   - tabel_perbandingan.csv")
print("   - ringkasan_presentasi.md")