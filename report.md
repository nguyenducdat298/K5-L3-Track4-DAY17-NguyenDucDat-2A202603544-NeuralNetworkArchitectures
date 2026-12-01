# Báo cáo Day 17 · K5 L3 · Track 4

## 1. So sánh MLP và CNN (tham số, `val_acc` và weight sharing)

| Model | Config | Params | `val_acc` (3 seeds) | `test_acc` (3 seeds) | `train_s` |
|---|---|---:|---:|---:|---:|
| `raw_mlp` | `default` | 50,890 | 95.23 ± 0.41% | 95.83 ± 0.34% | ~1.4s |
| `cnn` | `w8-flatten` | 9,098 | 98.09 ± 0.11% | 98.46 ± 0.09% | ~19.7s |

- CNN chỉ dùng **9,098 tham số** (ít hơn khoảng **5.6 lần** so với 50,890 tham số của MLP), nhưng đạt `val_acc` cao hơn **2.86 điểm phần trăm** (98.09% so với 95.23%).
- **Vai trò của weight sharing:** Thay vì gán trọng số riêng cho từng pixel trong 784 đầu vào như MLP, lớp tích chập dùng **cùng một kernel 3×3** trượt qua mọi vị trí không gian. Nhờ vậy CNN khai thác tính bất biến tịnh tiến cục bộ (nét gạch, góc cạnh xuất hiện ở bất kỳ đâu đều được phát hiện bởi cùng một bộ lọc), giảm mạnh số tham số cần học và tránh overfitting tốt hơn.

---

## 2. Kiểm tra xáo pixel (`--permute`, seed 0)

| Model | Config | `val_acc` (ảnh gốc) | `val_acc` (xáo pixel) | Chênh lệch |
|---|---|---:|---:|---:|
| `raw_mlp` | `default` | 94.82% | 95.28% | +0.46% |
| `cnn` | `w8-flatten` | 98.18% | 94.66% | -3.52% |

- **Ảnh hưởng của vị trí tương đối giữa các pixel:**
  - `raw_mlp` gần như **không bị ảnh hưởng** khi xáo cố định 784 pixel (thậm chí dao động nhẹ +0.46% do khởi tạo/batch), vì các phép nhân `x @ W1` coi 784 pixel là một vector độc lập, không có khái niệm lân cận không gian.
  - `cnn` giảm **3.52 điểm phần trăm** (`val_acc` từ 98.18% xuống 94.66%; `test_acc` từ 98.44% xuống 94.95%), vì kernel 3×3 giả định các pixel nằm cạnh nhau tạo thành nét vẽ có cấu trúc; khi xáo pixel, cấu trúc không gian cục bộ bị phá vỡ khiến bộ lọc 3×3 mất ưu thế.

---

## 3. So sánh các thay đổi ở seed 0 và đánh đổi

Ngưỡng lọc ở seed 0: `val_acc >= 98.18% - 0.50% = 97.68%` (so với `cnn w8-flatten` seed 0).

| Model | Config | Params | `val_acc` | `val_shift4` | `test_acc` | `shift4_acc` | `p95_ms` | `train_s` | Đạt ngưỡng? |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `cnn` | `w8-flatten` (gốc) | 9,098 | 98.18% | 61.14% | 98.44% | 62.91% | 0.315 | 19.4 | Baseline |
| `cnn` | `w8-flatten-aug2` | 9,098 | 98.02% | **90.94%** | 98.58% | **91.72%** | 0.497 | 21.1 | Có |
| `cnn` | `w8-flatten-bn` | 9,146 | 98.10% | 64.26% | 98.50% | 66.95% | 0.503 | 23.7 | Có |
| `cnn` | `w8-gap` | 1,418 | 66.24% | 64.88% | 66.95% | 65.13% | 0.362 | 19.0 | Không |
| `lstm` | `default` | 24,714 | 96.68% | 48.68% | 97.37% | 49.20% | 0.306 | 6.3 | Không |
| `cnn_attn` | `default` | 15,306 | 97.58% | 87.22% | 97.97% | 87.66% | 0.684 | 27.0 | Không |

- **So sánh kiến trúc khác CNN gốc:**
  - `lstm` (24,714 tham số) đọc ảnh theo từng hàng 28 bước nên train rất nhanh trên CPU (6.3s) và độ trễ thấp (`p95_ms = 0.306`), nhưng `val_acc` thấp hơn CNN (96.68%) và chịu dịch kém (`val_shift4 = 48.68%`) vì biểu diễn theo hàng nhạy cảm với dịch chuyển ngang.
  - `cnn_attn` (15,306 tham số) dùng conv stem + self-attention trên 49 token 7×7, giúp `val_shift4` tăng mạnh lên **87.22%** (so với 61.14% của CNN gốc) nhờ attention kết nối toàn cục, nhưng đánh đổi bằng độ trễ gấp đôi (`p95_ms = 0.684`), thời gian train lâu hơn (27.0s) và `val_acc` (97.58%) hơi thấp hơn ngưỡng 97.68% ở 2 epoch.
  - `cnn w8-gap` giảm số tham số xuống 1,418 và giữ khoảng cách `val_acc` – `val_shift4` rất nhỏ (66.24% vs 64.88%), nhưng biểu diễn quá hẹp khi chỉ có 16 kênh ở tầng cuối và 2 epoch nên độ chính xác chung quá thấp.

---

## 4. Cấu hình đã chọn, kết quả qua 3 seed và rủi ro thực tế

- **Cấu hình chọn:** `cnn` với config `w8-flatten-aug2` (`--model cnn --augment 2`).
- **Lý do chọn:** Trong các cấu hình đạt ngưỡng `val_acc >= 97.68%` ở seed 0, `w8-flatten-aug2` có `val_shift4` cao nhất (**90.94%**, tăng **+29.80 điểm phần trăm** so với CNN gốc), giữ nguyên số tham số (9,098) và chỉ làm `val_acc` giảm nhẹ 0.16 điểm phần trăm.
- **Số đo qua 3 seed (0, 1, 2):**
  - `val_acc`: **97.91 ± 0.11%** (gốc: 98.09 ± 0.11%)
  - `val_shift4`: **90.13 ± 0.72%** (gốc: 60.27 ± 1.48%)
  - `test_acc`: **98.52 ± 0.07%** (gốc: 98.46 ± 0.09%)
  - `shift2_acc`: **97.70 ± 0.08%** (gốc: 95.26 ± 0.72%)
  - `shift4_acc`: **91.05 ± 0.59%** (gốc: 62.89 ± 1.54%)
  - `p95_ms`: 0.311–0.497 ms trên CPU; `train_s`: ~21.5s.
- **Một rủi ro khi dùng thực tế:** Augmentation `--augment 2` chỉ dịch ảnh trong phạm vi `±2` pixel lúc huấn luyện và lớp cuối vẫn là `flatten` gắn với vị trí 7×7; nếu chữ số thực tế bị lệch lớn hơn (`±4` pixel trở lên), bị xoay, phóng to/thu nhỏ hoặc có nhiễu nền khác phân bố MNIST, độ chính xác vẫn giảm đáng kể (~91% ở dịch 4 pixel so với ~98.5% ở ảnh căn giữa).

---

## 5. Bước 4 · Diffusion (Bonus, chạy trên RTX 3090)

Huấn luyện `TinyUNet` (349,633 tham số) trong 3 epoch trên GPU (`cuda`, `train_s = 48.0s`, loss giảm từ `0.1309` xuống `0.0361`):

| Số lần gọi mạng (`network_calls`) | Thời gian sinh 64 ảnh (`seconds_for_64`) | Thời gian mỗi lần gọi (`ms_per_call`) | Ảnh đầu ra |
|---:|---:|---:|---|
| 200 | 1.23 s | 6.1 ms | `samples_200.png` |
| 20 | 0.10 s | 5.0 ms | `samples_20.png` |
| 5 | 0.02 s | 4.9 ms | `samples_5.png` |

- Thời gian sinh ảnh tỉ lệ thuận với số bước lấy mẫu (200 bước chậm hơn 20 bước khoảng 12× và chậm hơn 5 bước khoảng 60×). Ở 200 bước và 20 bước chữ số rõ nét, còn ở 5 bước ảnh bị nhiễu và mờ hơn do quá trình khử nhiễu quá thô.
