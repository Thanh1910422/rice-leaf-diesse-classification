# So sánh MobileNetV2 và DenseNet121 - bộ dữ liệu Rice_Leaf_AUG

Tập test: 229 ảnh CHUNG của 2 mô hình (tập test riêng: MobileNetV2 570 ảnh, DenseNet121 570 ảnh). Mọi chỉ số được tính lại trên tập chung này.

| Chỉ số | MobileNetV2 | DenseNet121 |
|---|---|---|
| Accuracy (%) | 93.01 | 98.69 |
| KTC 95% accuracy (%) | 89.0–95.7 | 96.2–99.6 |
| Precision macro | 0.9357 | 0.9876 |
| Recall macro | 0.9303 | 0.9872 |
| F1 macro | 0.9317 | 0.9872 |
| MCC | 0.9167 | 0.9843 |
| ROC-AUC macro | 0.9961 | 0.9998 |
| Test loss | 0.2022 | 0.1318 |
| Số tham số (triệu) | — | 7.04 |
| Dung lượng mô hình (MB) | — | 80.9 |
| Thời gian train (phút) | — | 256.5 |
| Thời gian dự đoán 1 ảnh (ms, CPU) | — | 40902.6 |

## F1-score và recall từng lớp

| Lớp | F1 MobileNetV2 | F1 DenseNet121 | Recall MobileNetV2 | Recall DenseNet121 |
|---|---|---|---|---|
| Bacterial Leaf Blight | 0.8916 | 0.9744 | 0.9487 | 0.9744 |
| Brown Spot | 0.9444 | 0.9863 | 0.9189 | 0.9730 |
| Healthy Rice Leaf | 0.9859 | 1.0000 | 0.9722 | 1.0000 |
| Leaf Blast | 0.8889 | 0.9750 | 0.9231 | 1.0000 |
| Leaf scald | 0.9296 | 1.0000 | 0.8919 | 1.0000 |
| Sheath Blight | 0.9500 | 0.9877 | 0.9268 | 0.9756 |

## Kiểm định McNemar (cùng tập test)

- Ảnh chỉ MobileNetV2 đúng (DenseNet121 sai): **1**
- Ảnh chỉ DenseNet121 đúng (MobileNetV2 sai): **14**
- p-value (McNemar chính xác): **0.0010** → khác biệt **có ý nghĩa thống kê** (p < 0.05).

## Biểu đồ

- `per_class_f1.png`: F1-score từng lớp
- `val_accuracy_curves.png`: validation accuracy theo epoch
- `confusion_matrices.png`: confusion matrix của 2 mô hình

*Ghi chú: mô hình thiếu `training_summary.json` (train bằng code cũ) nên không có số tham số / thời gian train. Train lại để có đủ số liệu.*