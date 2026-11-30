# `reproduce/`: scripts tái lập thí nghiệm

Thư mục này gom các chương trình chạy thí nghiệm theo từng phương pháp hoặc bộ dữ liệu. Mỗi tác vụ chỉ có một đường dẫn Python chính thức; các wrapper cũ nằm trực tiếp ở `reproduce/` đã được bỏ để tránh nhầm lẫn.

## Cấu trúc và mục đích

```text
reproduce/
├── README.md
├── __init__.py
├── common/                              # Dùng chung cho các phương pháp dedup
│   ├── __init__.py
│   ├── prepare_entity_dedup_gold.py     # Tạo gold JSON từ CSV đã gán nhãn
│   └── run_entity_dedup_eval.py         # Index MiniRAG/CRA-v1, chấm điểm graph
├── cra/                                 # CRA-v2
│   ├── __init__.py
│   └── run_cra_v2_complete_link.py      # Hậu xử lý graph bằng complete-link
├── ndakg_lopa/                          # NDAKG-LOPA và đánh giá theo article
│   ├── __init__.py
│   ├── run_ndakg_graph_ops.py           # Hàm trợ giúp merge/materialize graph
│   ├── run_ndakg_decision_tree.py       # Huấn luyện cây và tạo graph/decision log
│   ├── run_ndakg_article_cv.py          # Leave-one-article-out cố định cấu hình
│   └── run_ndakg_nested_article_cv.py   # Nested LOAO để chọn cấu hình và đánh giá
└── vnxx3045/                            # Pipeline corpus lịch sử và Q&A
    ├── __init__.py
    ├── index_kg.py                      # Index văn bản thành KG
    ├── evaluate_kg.py                   # Q&A MiniRAG mode=mini, câu đơn hoặc CSV
    ├── run_qna.py                       # Q&A CSV có resume và telemetry chi phí
    ├── inspect_graph.py                 # Thống kê/kiểm tra graph đã tạo
    ├── reset_neo4j.py                   # Xóa/reset dữ liệu Neo4j
    ├── build_qna_audit_subset.py         # Chuẩn bị tập câu hỏi Q&A để audit
    └── evaluate_qna_impact.py           # Chấm tác động graph lên chất lượng Q&A
```

`__init__.py` đánh dấu các thư mục Python package để có thể import module theo tên như `reproduce.common`. Các file `run_*.py`, `index_kg.py`, `evaluate_kg.py` và những file không bắt đầu bằng `run_` cũng có thể là lệnh chạy trực tiếp; ngoại lệ là `run_ndakg_graph_ops.py`, đây là module trợ giúp được import bởi các runner NDAKG-LOPA, không phải lệnh độc lập.

## Chọn lệnh theo công việc

Chạy các lệnh từ `adnkg/src` để `.env`, import và đường dẫn dataset được phân giải nhất quán. Dùng `python reproduce/.../file.py --help` để xem các tham số CLI có sẵn.

| Công việc | Lệnh chuẩn | Kết quả chính |
|---|---|---|
| Tạo gold inventory từ annotations | `python reproduce/common/prepare_entity_dedup_gold.py` | Gold JSON; không gọi model |
| So sánh indexing MiniRAG và CRA-v1 trên cùng dữ liệu | `python reproduce/common/run_entity_dedup_eval.py ...` | Hai graph, metrics, manifest và log trong output dir |
| Chạy CRA-v2 trên graph MiniRAG có sẵn | `python reproduce/cra/run_cra_v2_complete_link.py ...` | Graph đã merge, metrics và merge log; không gọi LLM/embedding |
| Tạo graph NDAKG-LOPA bằng decision tree | `python reproduce/ndakg_lopa/run_ndakg_decision_tree.py ...` | Graph, dự đoán cặp, giải thích đường đi trong cây |
| Đánh giá LOAO với cấu hình đã chọn trước | `python reproduce/ndakg_lopa/run_ndakg_article_cv.py ...` | Kết quả từng fold theo article |
| Chọn cấu hình lồng bên trong LOAO | `python reproduce/ndakg_lopa/run_ndakg_nested_article_cv.py ...` | Kết quả outer folds, cấu hình được chọn và artifacts giải thích |
| Index corpus VnXX3045 | `python reproduce/vnxx3045/index_kg.py ...` | KG và dữ liệu làm việc của MiniRAG |
| Hỏi một câu hoặc chạy query CSV với `mode=mini` | `python reproduce/vnxx3045/evaluate_kg.py ...` | CSV câu trả lời dạng legacy; không có telemetry đầy đủ |
| Chạy Q&A CSV có resume và đo thời gian/calls | `python reproduce/vnxx3045/run_qna.py ...` | CSV có thời gian query, số call và thời gian LLM/embedding |
| Kiểm tra kích thước/cấu trúc graph | `python reproduce/vnxx3045/inspect_graph.py ...` | Báo cáo graph và kiểm tra nguồn |
| Chuẩn bị/chấm Q&A impact | `python reproduce/vnxx3045/build_qna_audit_subset.py ...`, sau đó `python reproduce/vnxx3045/evaluate_qna_impact.py ...` | Tập audit và so sánh chất lượng/cost giữa các graph |

Các shell launcher tương ứng nằm ở `adnkg/src/scripts/`; README tại `scripts/README.md` liệt kê chúng. Ưu tiên runner Python trong bảng nếu cần truyền tham số rõ ràng hoặc lưu lệnh tái lập.

## Ví dụ: thí nghiệm entity dedup trên `dataset_ex`

```bash
cd adnkg/src
python reproduce/common/run_entity_dedup_eval.py \
  --source ../dataset_ex/entities.csv \
  --gold-entities ../dataset_ex/entities_gold.json \
  --run-id dataset-ex-run-01 \
  --output-dir ../output/entity-dedup
```

Runner dựng baseline MiniRAG và CRA-v1 với cùng đầu vào. Để chạy CRA-v2 riêng trên graph MiniRAG đã tạo:

```bash
python reproduce/cra/run_cra_v2_complete_link.py \
  --baseline-graph ../output/entity-dedup/dataset-ex-run-01/minirag/graph_chunk_entity_relation.graphml \
  --gold-entities ../dataset_ex/entities_gold.json \
  --output-dir ../output/entity-dedup/dataset-ex-run-01/cra-v2 \
  --threshold 0.65 --min-shared-neighbors 4
```

Thay `run-id` bằng tên duy nhất cho mỗi lần chạy để tránh ghi đè kết quả trước đó. CRA-v2 là bước hậu xử lý trên graph đã index, nên riêng bước này không gọi LLM hoặc embedding. Bước indexing MiniRAG trong runner vẫn dùng cấu hình model trong `.env`.

## Thiết lập, dữ liệu và đầu ra

- Tạo `adnkg/src/.env` từ `.env.example`, đặt model/provider, embedding, storage backend và timeout. Không commit `.env` hoặc thông tin bí mật.
- Dữ liệu đầu vào mặc định thường nằm dưới `adnkg/dataset/`; benchmark dedup mở rộng nằm ở `adnkg/dataset_ex/`. Truyền đường dẫn tường minh nếu chạy ở thư mục khác.
- Lưu kết quả sinh ra dưới `adnkg/output/`. Graph, CSV, logs, cache, bảng và file mô hình là output thí nghiệm, không đưa vào commit.
- `vnxx3045/reset_neo4j.py` có thể xóa dữ liệu trong database được cấu hình. Chỉ chạy khi thật sự muốn reset đúng database đó; kiểm tra `.env` và tham số xác nhận của script trước.
- Các script Q&A gọi model và có thể mất thời gian/chi phí. `run_qna.py` ghi telemetry theo câu hỏi, ghi từng hàng ngay sau khi chạy và tự tiếp tục từ câu đã có kết quả hợp lệ; dùng `--force` để chạy lại toàn bộ output file.
