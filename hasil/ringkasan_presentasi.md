# 📊 Ringkasan Perbandingan Model Deteksi Fusarium Oxysporum

## 🔍 Dataset
- **Train**: 200 gambar (100 Sehat, 100 Fusarium)
- **Test**: 100 gambar (50 Sehat, 50 Fusarium)

## 🏗️ Arsitektur
- **MobileNetV2**: Pretrained (DEFAULT), Input 224×224, Global Pool + FC.
- **FOMO**: MobileNetV2 Backbone (Pretrained) → AdaptivePool 12×12 → Conv1×1 (2 ch) → **Spatial Loss** (Weak Supervision). Inference: **MaxPool** spasial.

## 📈 Hasil Evaluasi (Test Set)
| Model | Accuracy | Recall (Macro) | F1-Score (Macro) |
|:---|:---:|:---:|:---:|
| MobileNetV2 | 0.7900 | 0.7900 | 0.7838 |
| FOMO (Grid 12×12) | 0.7400 | 0.7400 | 0.7241 |

## 💡 Kesimpulan
MobileNetV2 klasifikasi global superior pada dataset kecil. FOMO spatial loss memerlukan data lebih banyak untuk konvergensi optimal.

---
*Artefak generated without pandas/seaborn (AppLocker safe).*
