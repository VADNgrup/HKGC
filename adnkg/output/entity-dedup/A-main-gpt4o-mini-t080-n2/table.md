| Method | Nodes | Edges | Gold entities represented | Gold mentions | Gold positive pairs | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 634 | 565 | 332/2250 | 1541 | 27879 | 1.0000 | 0.9698 | 0.9847 | 1.0000 | 0.9577 | 0.9784 | 27038 | 0 | 841 |
| Lexical (surface normalization) | 633 | 565 | 332/2250 | 1541 | 27879 | 1.0000 | 0.9702 | 0.9849 | 1.0000 | 0.9588 | 0.9790 | 27047 | 0 | 832 |
| NDAKG (CRA, shared-neighbor min=2) | 578 | 557 | 321/2250 | 1268 | 13352 | 0.9928 | 0.9849 | 0.9888 | 0.9822 | 0.9784 | 0.9803 | 13151 | 96 | 201 |

### Common-mention intersection comparison (1186 mentions, 321 entities)

| Method | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 1.0000 | 0.9801 | 0.9899 | 1.0000 | 0.9649 | 0.9822 | 10821 | 0 | 220 |
| Lexical (surface normalization) | 1.0000 | 0.9809 | 0.9904 | 1.0000 | 0.9665 | 0.9829 | 10830 | 0 | 211 |
| NDAKG (CRA, shared-neighbor min=2) | 0.9913 | 0.9869 | 0.9891 | 0.9810 | 0.9786 | 0.9798 | 10896 | 96 | 145 |

Pair and B³ metrics are conditional on gold mention occurrences whose surface is represented in each indexed graph. Unmatched graph nodes are reported separately and are not treated as false positives.

### Nhận định sơ bộ (Run A — `gpt-4o-mini`, `threshold=0.80`, `min_shared_neighbors=2`)

1. **Cải thiện Recall nhưng đánh đổi nhẹ Precision trên giao tập chung (`1186` mentions, `321` entities):**
   - Khi xét độc lập từng đồ thị, `NDAKG (CRA)` giảm số nút từ `634` (`MiniRAG`) xuống `578` và đạt Pairwise F1 `0.9888`, B³ F1 `0.9803` (so với `0.9847` / `0.9784` ở `MiniRAG` và `0.9849` / `0.9790` ở `Lexical`).
   - Tuy nhiên, khi đối chiếu công bằng trên đúng giao tập `1186` mention cùng được cả ba phương pháp biểu diễn duy nhất: `NDAKG (CRA)` giảm `34,1%` số cặp bỏ sót (`FN`: `220` → `145`; Pairwise Recall `0.9801` → `0.9869`; B³ Recall `0.9649` → `0.9786`), nhưng phát sinh `96` cặp gộp nhầm (`FP=96`) làm Precision giảm (`Pair P`: `1.0000` → `0.9913`; `B³ P`: `1.0000` → `0.9810`), khiến Pairwise F1 (`0.9891`) và B³ F1 (`0.9798`) thấp hơn nhẹ so với `Lexical` (`0.9904` / `0.9829`) và `MiniRAG` (`0.9899` / `0.9822`).

2. **Độ bao phủ và bề mặt mơ hồ:**
   - Số bề mặt mơ hồ (`gold_surface_forms_ambiguous`) tăng từ `10` (`MiniRAG` và `Lexical`) lên `19` (`NDAKG`), làm số mention biểu diễn duy nhất (`gold_mentions_represented`) của `NDAKG` giảm từ `1541` xuống `1268` (`321/2250` thực thể so với `332/2250` ở `MiniRAG`).
   - Số nút ngoài danh mục gold (`graph_nodes_outside_gold_inventory`) giảm từ `271` (`MiniRAG` / `Lexical`) xuống `236` (`NDAKG`).

3. **Các nhóm lỗi điển hình (`FP=96`, `FN=201`):**
   - **Gộp nhầm (`FP=96`):**
     - *Bao hàm token tên ngắn trong tên dài (`sim = 1.0`):* `Bảo tàng Xô Viết Nghệ Tĩnh` ↔ `Xô Viết Nghệ Tĩnh`, `Bắc Kỳ` ↔ `Bắc Trung Kỳ` ↔ `Trung Kỳ`, `Các chính quyền Xô viết` ↔ `Các Xô viết`.
     - *Chạm đúng ngưỡng `0.80`:* `Việt Nam Quốc dân Đảng` ↔ `Đại Việt Quốc dân Đảng` (trùng `4/5` token).
     - *Gộp theo ngữ cảnh/hàng xóm:* `Cuộc hành quân Castor` ↔ `Cuộc hành quân Léa`.
   - **Bỏ sót gộp (`FN=201`):** chủ yếu là các cặp khác biệt hoàn toàn về bề mặt hoặc lệch kiểu thực thể như `Đế quốc Nhật Bản` ↔ `Nhật Bản`, `Hồ Chủ tịch` ↔ `Nguyễn Tất Thành` / `Nguyễn Sinh Cung`, `Thống chế Terauchi` ↔ `Terauchi Hisaichi`, `Quảng trường Puginier` ↔ `Quảng trường Ba Đình`, `Bảo Đại` ↔ `Công dân Vĩnh Thụy`.
