"""Compare MiniRAG, Lexical, CRA (v1), and TAMA across Human vs LLM tuple pools against entities_gold.json."""

import argparse
import copy
import csv
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
REPRODUCE_ROOT = Path(__file__).resolve().parent
for path in (str(SRC_ROOT), str(REPRODUCE_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from tama import TAMAEntityAligner, PERSON_TITLE_PREFIXES
from minirag.fuzzy_alignment import FloraEntityAligner
from minirag.kg.networkx_impl import NetworkXStorage
from minirag.operate import _merge_edges_then_upsert, _merge_nodes_then_upsert
from minirag.schema import normalize_entity_type
import prepare_entity_dedup_gold as peg
import run_entity_dedup_eval as eval_mod

DEFAULT_HUMAN_SOURCE = REPO_ROOT / "dataset" / "entities.csv"
DEFAULT_LLM_SOURCE = REPO_ROOT / "dataset" / ".raw" / "tuples.csv"
DEFAULT_GOLD = REPO_ROOT / "dataset" / "entities_gold.json"
DEFAULT_OUTPUT = REPO_ROOT / "output" / "tuple-pool-eval"

METHOD_LABELS = {
    "minirag": "MiniRAG",
    "lexical": "Lexical (surface norm)",
    "cra": "NDAKG (CRA v1)",
    "tama": "TAMA",
}


def canonical_node_name(name: str) -> str:
    return unicodedata.normalize("NFC", name).strip().upper()


def infer_entity_type(name: str) -> str:
    norm_name = canonical_node_name(name)
    inferred = normalize_entity_type(norm_name, "UNKNOWN")
    if inferred != "UNKNOWN":
        return inferred
    for prefix in PERSON_TITLE_PREFIXES:
        if norm_name.startswith(prefix + " "):
            return "PERSON"
    return "UNKNOWN"


def extract_time_range(time_fields: List[str]) -> str:
    years: List[int] = []
    for raw in time_fields:
        for y in re.findall(r"\b(\d{4})\b", str(raw)):
            years.append(int(y))
    if not years:
        return "unknown"
    min_y, max_y = min(years), max(years)
    return str(min_y) if min_y == max_y else f"{min_y}-{max_y}"


def load_tuple_pool_chunks(
    csv_path: Path, tuple_column: str
) -> Tuple[List[Tuple[str, Tuple[dict, dict]]], dict]:
    """Converts every non-empty paragraph row's tuples into an ordered chunk (m_nodes, m_edges)."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if tuple_column not in (reader.fieldnames or []):
            raise ValueError(f"Column {tuple_column!r} not found in {csv_path}: {reader.fieldnames}")
        rows = list(reader)

    chunks: List[Tuple[str, Tuple[dict, dict]]] = []
    tuple_count = 0
    edge_count = 0
    paragraph_count = 0

    for row_number, row in enumerate(rows, start=2):
        paragraph = (row.get("Paragraph") or "").strip()
        if not paragraph:
            continue
        paragraph_count += 1
        chunk_id = f"row-{row_number:04d}"
        m_nodes: Dict[str, List[dict]] = defaultdict(list)
        m_edges: Dict[Tuple[str, str], List[dict]] = defaultdict(list)

        cell_text = row.get(tuple_column) or ""
        for raw_tuple in peg.iter_parenthesized_tuples(cell_text):
            fields = peg.parse_tuple_fields(raw_tuple)
            if not fields or len(fields) < 3:
                continue

            end = len(fields)
            removed_time_fields = 0
            while (
                end > 3
                and removed_time_fields < 3
                and peg.TIME_VALUE.fullmatch(fields[end - 1].strip())
            ):
                end -= 1
                removed_time_fields += 1

            content = fields[:end]
            time_fields = fields[end:]
            if len(content) < 3:
                continue

            relation_index = 1
            if len(content) >= 6 and peg.normalize_name(content[4]) == "phá kho thóc":
                relation_index = 4

            subj_raw = peg.clean_name(", ".join(content[:relation_index]))
            rel_raw = peg.clean_name(content[relation_index])
            obj_raw = peg.clean_name(", ".join(content[relation_index + 1 :]))
            if not subj_raw or not obj_raw:
                continue

            subj = canonical_node_name(subj_raw)
            obj = canonical_node_name(obj_raw)
            if not subj or not obj:
                continue

            tuple_count += 1
            time_range = extract_time_range(time_fields)
            desc = f"{subj_raw} {rel_raw} {obj_raw}".strip()

            for ent in (subj, obj):
                m_nodes[ent].append(
                    {
                        "entity_name": ent,
                        "entity_type": infer_entity_type(ent),
                        "alternate_names": [],
                        "description": desc,
                        "time_range": time_range,
                        "geo_location": "unknown",
                        "source_id": chunk_id,
                    }
                )

            if subj != obj:
                edge_count += 1
                edge_key = tuple(sorted((subj, obj)))
                m_edges[edge_key].append(
                    {
                        "src_id": subj,
                        "tgt_id": obj,
                        "weight": 1.0,
                        "description": desc,
                        "keywords": rel_raw or "related",
                        "time_range": time_range,
                        "source_id": chunk_id,
                    }
                )

        chunks.append((chunk_id, (dict(m_nodes), dict(m_edges))))

    stats = {
        "paragraph_count": paragraph_count,
        "tuple_count": tuple_count,
        "raw_edge_count": edge_count,
    }
    return chunks, stats


def build_graph_from_pool(
    chunks: List[Tuple[str, Tuple[dict, dict]]],
    method_dir: Path,
    mode: str,
    threshold: float,
    min_shared_neighbors: int,
    neighborhood_prior: float,
) -> Path:
    method_dir.mkdir(parents=True, exist_ok=True)
    log_path = method_dir / "fuzzy_alignment_decision_log.txt"
    if log_path.exists():
        log_path.unlink()

    global_config = {
        "working_dir": str(method_dir),
        "enable_fuzzy_logic": mode in {"cra", "tama"},
        "fl_min_shared_neighbors": min_shared_neighbors,
        "fl_enable_type_check": True,
        "fl_enable_neighborhood": True,
        "fl_enable_temporal_guard": True,
        "fl_enable_event_desc_guard": True,
        "fl_tama": mode == "tama",
        "fl_weighted_neighborhood": True,
        "fl_neighborhood_prior": neighborhood_prior,
        "tiktoken_model_name": "gpt-4o-mini",
        "entity_summary_to_max_tokens": 500,
    }
    kg = NetworkXStorage(namespace="chunk_entity_relation", global_config=global_config)

    async def _build() -> None:
        if mode == "minirag":
            maybe_nodes = defaultdict(list)
            maybe_edges = defaultdict(list)
            for _chunk_id, (raw_nodes, raw_edges) in chunks:
                for k, v in raw_nodes.items():
                    maybe_nodes[k].extend(copy.deepcopy(v))
                for k, v in raw_edges.items():
                    maybe_edges[tuple(sorted(k))].extend(copy.deepcopy(v))
            for k, v in maybe_nodes.items():
                await _merge_nodes_then_upsert(k, v, kg, global_config)
            for k, v in maybe_edges.items():
                await _merge_edges_then_upsert(k[0], k[1], v, kg, global_config)
        else:
            aligner_cls = TAMAEntityAligner if mode == "tama" else FloraEntityAligner
            aligner = aligner_cls(
                global_config=global_config,
                embedding_func=None,
                thres_sim=threshold,
                thres_map=threshold,
                use_llm_fuzzy=False,
            )
            for _chunk_id, (raw_nodes, raw_edges) in chunks:
                m_nodes = copy.deepcopy(raw_nodes)
                m_edges = copy.deepcopy(raw_edges)
                if not m_nodes and not m_edges:
                    continue
                aligned_nodes, aligned_edges = await aligner.align(m_nodes, m_edges, kg)
                for k, v in aligned_nodes.items():
                    await _merge_nodes_then_upsert(k, v, kg, global_config)
                for k, v in aligned_edges.items():
                    await _merge_edges_then_upsert(k[0], k[1], v, kg, global_config)
        await kg.index_done_callback()

    eval_mod._run_coro(_build())
    return method_dir / eval_mod.GRAPH_FILENAME


METRICS_SECTION_MD = """## 3. Cách tính các độ đo đánh giá (Evaluation Metrics)

Các độ đo được tính tự động bởi `run_entity_dedup_eval.py` trên tập đối chiếu chuẩn `entities_gold.json` theo quy trình 4 bước:

### 3.1. Ánh xạ mention & Độ phủ (`Nodes`, `Edges`, `Gold Coverage`)
- Từ đồ thị đầu ra $G = (V, E)$, mỗi nút $v \\in V$ mang một tập bề mặt $S(v) = \\{\\text{entity\\_name}(v)\\} \\cup \\text{alternate\\_names}(v)$ (được chuẩn hóa Unicode/chữ hoa/khoảng trắng).
- Một bề mặt gold $s$ được xem là **biểu diễn duy nhất** nếu xuất hiện ở **đúng 1 nút** trong $G$ ($|\\{v \\in V : s \\in S(v)\\}| = 1$). Các bề mặt xuất hiện ở $\\ge 2$ nút (bề mặt mơ hồ) bị loại khỏi tập chấm điểm $M_{\\text{rep}}$.
- **Nodes / Edges**: tổng số nút $|V|$ và tổng số cạnh $|E|$ còn lại sau khi khử trùng lặp (đồ thị gộp tốt hơn sẽ có $|V|$ gọn hơn mà không làm tăng gộp nhầm).
- **Gold Coverage**: số thực thể gold có ít nhất 1 mention thuộc $M_{\\text{rep}}$ trên tổng số thực thể gold ($|E_{\\text{gold}}| = 2250$):
  $$\\text{Gold Coverage} = \\frac{|E_{\\text{rep}}|}{|E_{\\text{gold}}|}$$

### 3.2. Độ đo theo cặp — Pairwise (`Precision`, `Recall`, `F1`, `FP`, `FN`)
Xét tất cả $\\binom{|M_{\\text{rep}}|}{2}$ cặp mention $(m_i, m_j)$ trong tập $M_{\\text{rep}}$. Gọi $g(m)$ là mã thực thể gold của $m$ và $c(m) \\in V$ là nút dự đoán chứa $m$:
- **$TP$**: số cặp mà $g(m_i) = g(m_j)$ và $c(m_i) = c(m_j)$ (gộp đúng).
- **$FP$** *(gộp nhầm)*: số cặp mà $g(m_i) \\neq g(m_j)$ nhưng $c(m_i) = c(m_j)$.
- **$FN$** *(bỏ sót gộp)*: số cặp mà $g(m_i) = g(m_j)$ nhưng $c(m_i) \\neq c(m_j)$.

Từ đó:
$$\\text{Pairwise Precision} = \\frac{TP}{TP + FP}, \\qquad \\text{Pairwise Recall} = \\frac{TP}{TP + FN}, \\qquad \\text{Pairwise F1} = \\frac{2 \\cdot P \\cdot R}{P + R} = \\frac{2TP}{2TP + FP + FN}$$

### 3.3. Độ đo phân cụm $B^3$ (`Precision`, `Recall`, `F1` — Bagga & Baldwin, 1998)
Với mỗi mention $m \\in M_{\\text{rep}}$, gọi $C(m) = \\{m' \\in M_{\\text{rep}} : c(m') = c(m)\\}$ là cụm dự đoán chứa $m$ và $G(m) = \\{m' \\in M_{\\text{rep}} : g(m') = g(m)\\}$ là cụm gold chứa $m$:
$$P_{B^3}(m) = \\frac{|C(m) \\cap G(m)|}{|C(m)|}, \\qquad R_{B^3}(m) = \\frac{|C(m) \\cap G(m)|}{|G(m)|}$$
Lấy trung bình đều trên toàn bộ $N = |M_{\\text{rep}}|$ mentions:
$$\\text{B}^3\\text{ Precision} = \\frac{1}{N} \\sum_{m \\in M_{\\text{rep}}} P_{B^3}(m), \\qquad \\text{B}^3\\text{ Recall} = \\frac{1}{N} \\sum_{m \\in M_{\\text{rep}}} R_{B^3}(m), \\qquad \\text{B}^3\\text{ F1} = \\frac{2 \\cdot P_{B^3} \\cdot R_{B^3}}{P_{B^3} + R_{B^3}}$$

> **Ý nghĩa khi dùng song song Pairwise và $B^3$**: Độ đo **Pairwise** tăng bình phương $O(k^2)$ theo kích thước thực thể lớn (phạt rất mạnh nếu gộp nhầm hoặc tách nhầm ở thực thể xuất hiện dày đặc như *Hồ Chí Minh*, *Điện Biên Phủ*), trong khi **$B^3$** cân bằng trọng số đều cho mọi mention nên phản ánh tốt chất lượng phân cụm trên toàn đồ thị.

### 3.4. Giao tập chung (`Common-Mention Intersection`)
Vì mỗi phương pháp có thể tạo ra tập $M_{\\text{rep}}^{(k)}$ khác nhau đôi chút (ví dụ phương pháp gộp mạnh làm một số bề mặt rơi vào mơ hồ), bảng **Common-mention intersection** lọc về đúng tập giao $M_{\\text{common}} = \\bigcap_k M_{\\text{rep}}^{(k)}$ rồi tính lại đúng các công thức ở mục 3.2 và 3.3 trên cùng một tập mention đầu vào để so sánh công bằng."""

ANALYSIS_SECTION_MD = """## 4. Nhận xét và Phân tích chi tiết kết quả thực nghiệm

### 4.1. So sánh hiệu năng các phương pháp (`MiniRAG`, `Lexical`, `CRA v1`, `TAMA`)
- **CRA v1 sụp đổ trên đồ thị quy mô ~2.400 nút**: Do dùng độ tương đồng bao hàm bất đối xứng (tên ngắn nằm trong tên dài đạt `1.0`) và Union-Find bắc cầu ở Pha 1, CRA v1 gộp nhầm dây chuyền rất mạnh. Trên **Human pool**, CRA v1 phát sinh **`3.726` cặp `FP`**, đẩy **`100` bề mặt** vào trạng thái mơ hồ, làm `Pairwise Precision` tụt xuống **`0.5463`** (so với `1.0000` của MiniRAG) và kéo `Pairwise F1` / $B^3$ F1 xuống thấp nhất bảng (`0.5825` / `0.8460`). Xu hướng tương tự lặp lại trên **LLM pool** (`FP=1.182`, `89` bề mặt mơ hồ, `Pairwise F1=0.6571`, $B^3$ F1 `= 0.8974`).
- **TAMA khắc phục triệt để hiện tượng vỡ Precision của CRA v1**: Nhờ lọc alias rác, đổi sang Jaccard đối xứng, complete-linkage cục bộ và **Smoothed Adamic-Adar Weighted Neighborhood**, TAMA giảm **`89,8%`–`92,3%`** số cặp gộp nhầm (`FP`: `3.726 → 380` ở Human; `1.182 → 91` ở LLM) và giảm **`94,4%`–`98,0%`** bề mặt mơ hồ (`100 → 2` ở Human; `89 → 5` ở LLM).
- **Vượt trội ở điểm tổng hợp toàn đồ thị**: Trên cả hai tập, **TAMA đạt `Pairwise F1` và $B^3$ F1 cao nhất**:
  - Human pool: `Pairwise F1 = 0.8151` (**+0.1024** so với MiniRAG/Lexical `0.7127`; **+0.2326** so với CRA v1), $B^3$ F1 `= 0.9421`.
  - LLM pool: `Pairwise F1 = 0.8507` (**+0.1277** so với Lexical `0.7230`; **+0.1936** so với CRA v1), $B^3$ F1 `= 0.9433`.

### 4.2. Giải thích chênh lệch giữa bảng Toàn đồ thị và Giao tập chung (`Common-Mention Intersection`)
Một điểm cần phân tích kỹ khi viết báo cáo là: TAMA vượt MiniRAG rất mạnh trên bảng **toàn đồ thị**, nhưng trên bảng **Common-mention intersection** lại thấp hơn nhẹ (`0.7282` vs `0.7335` ở Human; `0.7863` vs `0.7874` ở LLM). Nguyên nhân gồm 2 phần:
1. **Ảnh hưởng của `2`–`5` bề mặt mơ hồ trên thực thể tần suất cao**: Trong toàn bộ `2.304`–`2.398` nút, TAMA chỉ còn `2` bề mặt mơ hồ ở Human (`Hồ Chí Minh`, `Việt Nam Dân chủ Cộng hòa`) và `5` bề mặt ở LLM (`Bộ đội Việt Nam`, `Chủ tịch Hồ Chí Minh`, `Hồ Chí Minh`, `Pháp`, `Việt Nam Dân chủ Cộng hòa`). Vì các cụm lớn có số cặp tăng theo $O(k^2)$, khi một phần mention của *Hồ Chí Minh* bị loại khỏi $M_{\\text{rep}}$, tổng số cặp dương của gold giảm mạnh (`93.475 → 51.454` ở Human; `84.650 → 34.650` ở LLM), làm `Pairwise Recall` toàn đồ thị tăng mạnh (`0.5536 → 0.6930`).
2. **Đánh đổi Precision–Recall trên đúng cùng tập mention**: Khi lọc về giao tập chung (`3.554` mentions ở Human; `2.162` mentions ở LLM) để đối chiếu hoàn toàn công bằng, TAMA **vẫn tăng được Recall thật sự** (`Pairwise Recall`: `0.5792 → 0.5921` ở Human, `0.6493 → 0.6598` ở LLM; $B^3$ Recall: `0.9357 → 0.9426` và `0.9340 → 0.9410`), nhưng lượng `FP` còn lại (`245` / `91`) kéo `Pairwise Precision` xuống `0.9456` / `0.9729`, khiến `F1` trên giao tập chung thấp hơn `0.0053` (Human) và `0.0024` (LLM) so với baseline không gộp (`MiniRAG`/`Lexical`).

### 4.3. So sánh Human Tuple Pool (`entities.csv`) vs LLM Tuple Pool (`tuples.csv` — `gpt-4.1-mini`)
- **Độ phủ trên tập chuẩn (`Gold Coverage`)**:
  - **Human pool (`2.464` tuples)** phủ `2250/2250` (`100%`) thực thể gold vì `entities_gold.json` được xây trực tiếp từ bề mặt của tập này.
  - **LLM pool (`2.694` tuples)** được `gpt-4.1-mini` trích độc lập chỉ từ `paragraph.xlsx` (không nhìn `entities.csv`), đạt độ phủ **`1216/2250` (`54,0%`)** thực thể gold và `3.472` mentions. Sự chênh lệch này không phải do LLM trích thiếu thông tin (LLM trích nhiều tuple hơn cả người: `2.694` vs `2.464`), mà chủ yếu do **ranh giới phân tách cụm danh từ khác nhau** giữa người gán nhãn và LLM (LLM tách chi tiết thành nhiều thực thể nguyên tử hơn và dùng cách diễn đạt hơi khác trên các đối tượng phụ).
- **Tính nhất quán của thuật toán qua 2 nguồn trích xuất**:
  - Thứ hạng hiệu năng trên cả 2 pool hoàn toàn nhất quán (`TAMA > MiniRAG ≈ Lexical >> CRA v1` ở toàn đồ thị).
  - Đáng chú ý, trên **LLM pool**, chất lượng khử trùng lặp của TAMA **sạch hơn cả Human pool** (`FP` chỉ còn **`91`** so với `380`, `Pairwise Precision = 0.9965` vs `0.9895`, `Pairwise F1 = 0.8507` vs `0.8151`). Nguyên nhân là nhờ Stage 2 của `extract_tuples.py` đã lọc hết tuple thiếu `O` và tách triệt để địa điểm `tại`/`ở` khỏi `O`, tạo ra các nút nguyên tử ít gây nhiễu chồng chéo token hơn.

### 4.4. Phân tích các nhóm lỗi điển hình của `TAMA`
- **3 nhóm gộp nhầm (`FP`: `380` ở Human, `91` ở LLM)**:
  1. **Cắt tiền tố chức danh vào tên quốc gia/tổ chức** *(chiếm `110/380` cặp `FP` ở Human)*: Ví dụ `TỔNG THỐNG PHÁP` được suy kiểu `PERSON`, còn `PHÁP` có kiểu `UNKNOWN`; hàm `strip_person_title` cắt tiền tố `TỔNG THỐNG` khiến hai nút gộp nhầm với `id_sim = 1.0`.
  2. **Khác biệt từ chỉ lượng/tập hợp có độ trùng Jaccard cao**: Ví dụ `CHÍNH QUYỀN XÔ VIẾT` ↔ `CÁC CHÍNH QUYỀN XÔ VIẾT` (`84` cặp `FP` ở Human), `DÂN QUÂN TỰ VỆ` ↔ `ĐỘI DÂN QUÂN TỰ VỆ`, `MÁY BAY C-119` ↔ `16 MÁY BAY C-119`, `QUÂN ĐỘI TƯỞNG GIỚI THẠCH` ↔ `QUÂN TƯỞNG GIỚI THẠCH`.
  3. **Tên tổ chức/quốc gia gần nhau về mặt chữ**: Ví dụ `TRUNG HOA DÂN QUỐC` ↔ `TRUNG HOA QUỐC DÂN ĐẢNG`.
- **3 nhóm bỏ sót (`FN`: `15.798` ở Human, `8.935` ở LLM)**:
  1. **Viết tắt và biệt danh lịch sử không trùng token** *(chiếm tỷ lệ lớn nhất)*: `QUÂN ĐỘI NHÂN DÂN VIỆT NAM` ↔ `QĐNDVN` (`3.200` cặp ở Human), `HOA KỲ` ↔ `MỸ` (`770` cặp), `NGUYỄN ÁI QUỐC` ↔ `NGUYỄN TẤT THÀNH` ↔ `NGUYỄN SINH CUNG` ↔ `VĂN BA` (> `4.000` cặp).
  2. **Rút gọn họ tên & từ định loại**: `TƯỚNG GIÁP` ↔ `VÕ NGUYÊN GIÁP` (`348` cặp ở LLM), `TẬP ĐOÀN CỨ ĐIỂM ĐIỆN BIÊN PHỦ` ↔ `ĐIỆN BIÊN PHỦ` (`615` cặp), `PHONG TRÀO VIỆT MINH` ↔ `VIỆT MINH` (`336` cặp).
  3. **Phụ thuộc thứ tự chunk**: Một số nút như `HỒ CHÍ MINH` ↔ `CHỦ TỊCH HỒ CHÍ MINH` xuất hiện qua lại ở nhiều chunk đầu–cuối, khiến một nút không được gộp lại về sau và tạo ra `2`–`5` bề mặt mơ hồ.

### 4.5. Định hướng cải tiến trực tiếp cho `TAMA`
Từ các phân tích thực nghiệm trên, 4 bước cải tiến mang lại tác động rõ ràng nhất cho phiên bản `TAMA+` tiếp theo là:
1. **Chặn cắt danh xưng sai ngữ cảnh**: Không áp dụng `strip_person_title` nếu phần còn lại sau khi cắt trùng với thực thể đã biết mang kiểu `PLACE`/`ORGANIZATION` hoặc là tên quốc gia (`PHÁP`, `MỸ`, `NHẬT`...) → triệt tiêu ngay lỗi `TỔNG THỐNG PHÁP` ↔ `PHÁP`.
2. **Global Consolidation Pass sau khi nạp hết chunk**: Chạy thêm 1 vòng hợp nhất toàn đồ thị để xóa `2`–`5` bề mặt mơ hồ (`Hồ Chí Minh`, `Việt Nam Dân chủ Cộng hòa`, `Pháp`), giúp đánh giá `Common-mention` không bị mất các cụm tần suất cao.
3. **Nhận diện viết tắt & khớp họ rút gọn có kiểm chứng ngữ cảnh**: Hỗ trợ nhận diện viết tắt tiếng Việt (`QĐNDVN`) và gộp tên rút gọn (`TƯỚNG GIÁP` ↔ `VÕ NGUYÊN GIÁP`) khi có xác nhận láng giềng Adamic-Adar và không mơ hồ trong Core KG.
4. **Khai thác `embedding_func` / Selective LLM Gate ở vùng xám**: Sử dụng embedding mô tả kết hợp ngữ cảnh đồ thị cho nhóm biệt danh lịch sử hoàn toàn khác mặt chữ (`MỸ` ↔ `HOA KỲ`, `NGUYỄN ÁI QUỐC` ↔ `NGUYỄN TẤT THÀNH`)."""


METHODS_ORDER = ("minirag", "lexical", "cra", "tama")
HIGHER_BETTER_KEYS = (
    "pairwise_precision",
    "pairwise_recall",
    "pairwise_f1",
    "b3_precision",
    "b3_recall",
    "b3_f1",
)
LOWER_BETTER_KEYS = ("fp_false_merge", "fn_missed_merge")


def _compute_best_metrics(results: dict) -> dict:
    best = {}
    for key in HIGHER_BETTER_KEYS:
        vals = [
            round(float(results[m][key]), 4)
            for m in METHODS_ORDER
            if results[m].get(key) is not None
        ]
        best[key] = max(vals) if vals else None
    for key in LOWER_BETTER_KEYS:
        vals = [
            int(results[m][key])
            for m in METHODS_ORDER
            if results[m].get(key) is not None
        ]
        best[key] = min(vals) if vals else None
    return best


def _fmt_cell(r: dict, key: str, best: dict, is_int: bool = False, latex: bool = False) -> str:
    val = r.get(key)
    if val is None:
        return "N/A"
    if is_int:
        text = str(int(val))
        is_best = best.get(key) is not None and int(val) == best[key]
    else:
        text = eval_mod.format_metric(val)
        is_best = best.get(key) is not None and round(float(val), 4) == best[key]
    if not is_best:
        return text
    return f"\\textbf{{{text}}}" if latex else f"<strong>{text}</strong>"


def _html_row(cells: List[Tuple[str, str]]) -> str:
    rendered = []
    for content, align in cells:
        if align == "right":
            rendered.append(f'<td align="right">{content}</td>')
        else:
            rendered.append(f"<td>{content}</td>")
    return "    <tr>" + "".join(rendered) + "</tr>"


def format_pool_tables(
    pool_title: str,
    pool_stats: dict,
    results: dict,
    common_comparison: dict,
) -> List[str]:
    best_main = _compute_best_metrics(results)
    lines = [
        f"## {pool_title}",
        "",
        f"- Paragraphs: `{pool_stats['paragraph_count']}`, Valid tuples: `{pool_stats['tuple_count']}`, Raw edges: `{pool_stats['raw_edge_count']}`",
        "",
        "<table>",
        "  <thead>",
        "    <tr>",
        '      <th rowspan="2" align="left">Method</th>',
        '      <th rowspan="2" align="right">Nodes</th>',
        '      <th rowspan="2" align="right">Edges</th>',
        '      <th rowspan="2" align="right">Gold Coverage</th>',
        '      <th colspan="3" align="center">Pairwise</th>',
        '      <th colspan="3" align="center">B<sup>3</sup></th>',
        '      <th rowspan="2" align="right">FP</th>',
        '      <th rowspan="2" align="right">FN</th>',
        "    </tr>",
        "    <tr>",
        '      <th align="right">Precision</th>',
        '      <th align="right">Recall</th>',
        '      <th align="right">F1</th>',
        '      <th align="right">Precision</th>',
        '      <th align="right">Recall</th>',
        '      <th align="right">F1</th>',
        "    </tr>",
        "  </thead>",
        "  <tbody>",
    ]
    for method in METHODS_ORDER:
        r = results[method]
        cells = [
            (METHOD_LABELS[method], "left"),
            (str(r["nodes"]), "right"),
            (str(r["edges"]), "right"),
            (f"{r['gold_entities_represented']}/{r['gold_entities_total']}", "right"),
            (_fmt_cell(r, "pairwise_precision", best_main), "right"),
            (_fmt_cell(r, "pairwise_recall", best_main), "right"),
            (_fmt_cell(r, "pairwise_f1", best_main), "right"),
            (_fmt_cell(r, "b3_precision", best_main), "right"),
            (_fmt_cell(r, "b3_recall", best_main), "right"),
            (_fmt_cell(r, "b3_f1", best_main), "right"),
            (_fmt_cell(r, "fp_false_merge", best_main, is_int=True), "right"),
            (_fmt_cell(r, "fn_missed_merge", best_main, is_int=True), "right"),
        ]
        lines.append(_html_row(cells))
    lines.extend(["  </tbody>", "</table>", ""])

    common_methods = common_comparison["methods"]
    best_common = _compute_best_metrics(common_methods)
    lines.extend(
        [
            f"### Common-mention intersection ({common_comparison['common_mentions_count']} mentions, {common_comparison['common_entities_count']} entities)",
            "",
            "<table>",
            "  <thead>",
            "    <tr>",
            '      <th rowspan="2" align="left">Method</th>',
            '      <th colspan="3" align="center">Pairwise</th>',
            '      <th colspan="3" align="center">B<sup>3</sup></th>',
            '      <th rowspan="2" align="right">FP</th>',
            '      <th rowspan="2" align="right">FN</th>',
            "    </tr>",
            "    <tr>",
            '      <th align="right">Precision</th>',
            '      <th align="right">Recall</th>',
            '      <th align="right">F1</th>',
            '      <th align="right">Precision</th>',
            '      <th align="right">Recall</th>',
            '      <th align="right">F1</th>',
            "    </tr>",
            "  </thead>",
            "  <tbody>",
        ]
    )
    for method in METHODS_ORDER:
        r = common_methods[method]
        cells = [
            (METHOD_LABELS[method], "left"),
            (_fmt_cell(r, "pairwise_precision", best_common), "right"),
            (_fmt_cell(r, "pairwise_recall", best_common), "right"),
            (_fmt_cell(r, "pairwise_f1", best_common), "right"),
            (_fmt_cell(r, "b3_precision", best_common), "right"),
            (_fmt_cell(r, "b3_recall", best_common), "right"),
            (_fmt_cell(r, "b3_f1", best_common), "right"),
            (_fmt_cell(r, "fp_false_merge", best_common, is_int=True), "right"),
            (_fmt_cell(r, "fn_missed_merge", best_common, is_int=True), "right"),
        ]
        lines.append(_html_row(cells))
    lines.extend(["  </tbody>", "</table>", ""])
    return lines


def _latex_pool_table(
    caption: str,
    label: str,
    results: dict,
    include_coverage: bool = True,
) -> List[str]:
    best = _compute_best_metrics(results)
    if include_coverage:
        col_spec = "l|rrr|rrr|rrr|rr"
        header1 = (
            r"\multirow{2}{*}{Method} & \multirow{2}{*}{Nodes} & \multirow{2}{*}{Edges} & \multirow{2}{*}{Gold Coverage} & "
            r"\multicolumn{3}{c|}{Pairwise} & \multicolumn{3}{c|}{$B^3$} & "
            r"\multirow{2}{*}{FP} & \multirow{2}{*}{FN} \\"
        )
        cmid = r"\cmidrule(lr){5-7} \cmidrule(lr){8-10}"
        header2 = r" &  &  &  & Precision & Recall & F1 & Precision & Recall & F1 &  &  \\"
    else:
        col_spec = "l|rrr|rrr|rr"
        header1 = (
            r"\multirow{2}{*}{Method} & "
            r"\multicolumn{3}{c|}{Pairwise} & \multicolumn{3}{c|}{$B^3$} & "
            r"\multirow{2}{*}{FP} & \multirow{2}{*}{FN} \\"
        )
        cmid = r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}"
        header2 = r" & Precision & Recall & F1 & Precision & Recall & F1 &  &  \\"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        header1,
        cmid,
        header2,
        r"\midrule",
    ]
    for method in METHODS_ORDER:
        r = results[method]
        name = METHOD_LABELS[method]
        metrics_part = (
            f"{_fmt_cell(r, 'pairwise_precision', best, latex=True)} & "
            f"{_fmt_cell(r, 'pairwise_recall', best, latex=True)} & "
            f"{_fmt_cell(r, 'pairwise_f1', best, latex=True)} & "
            f"{_fmt_cell(r, 'b3_precision', best, latex=True)} & "
            f"{_fmt_cell(r, 'b3_recall', best, latex=True)} & "
            f"{_fmt_cell(r, 'b3_f1', best, latex=True)} & "
            f"{_fmt_cell(r, 'fp_false_merge', best, is_int=True, latex=True)} & "
            f"{_fmt_cell(r, 'fn_missed_merge', best, is_int=True, latex=True)} \\\\"
        )
        if include_coverage:
            row = f"{name} & {r['nodes']} & {r['edges']} & {r['gold_entities_represented']}/{r['gold_entities_total']} & {metrics_part}"
        else:
            row = f"{name} & {metrics_part}"
        lines.append(row)
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return lines


def format_latex_tables(human_payload: dict, llm_payload: dict) -> str:
    lines = [
        "% Requires \\usepackage{booktabs,multirow}",
        "",
    ]
    lines.extend(
        _latex_pool_table(
            r"Entity deduplication on the Human tuple pool (\texttt{entities.csv}).",
            "tab:tuple-pool-human",
            human_payload["methods"],
            include_coverage=True,
        )
    )
    lines.extend(
        _latex_pool_table(
            r"Common-mention intersection on the Human tuple pool.",
            "tab:tuple-pool-human-common",
            human_payload["common_mention_comparison"]["methods"],
            include_coverage=False,
        )
    )
    lines.extend(
        _latex_pool_table(
            r"Entity deduplication on the LLM tuple pool (\texttt{tuples.csv}).",
            "tab:tuple-pool-llm",
            llm_payload["methods"],
            include_coverage=True,
        )
    )
    lines.extend(
        _latex_pool_table(
            r"Common-mention intersection on the LLM tuple pool.",
            "tab:tuple-pool-llm-common",
            llm_payload["common_mention_comparison"]["methods"],
            include_coverage=False,
        )
    )
    return "\n".join(lines)


def evaluate_pool(
    pool_name: str,
    csv_path: Path,
    tuple_column: str,
    gold_path: Path,
    run_dir: Path,
    threshold: float,
    min_shared_neighbors: int,
    neighborhood_prior: float,
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    chunks, pool_stats = load_tuple_pool_chunks(csv_path, tuple_column)
    print(f"\n[{pool_name}] Loaded {pool_stats['tuple_count']} tuples across {len(chunks)} chunks from {csv_path}")

    graph_paths: Dict[str, Path] = {}
    results: Dict[str, dict] = {}

    minirag_graph = build_graph_from_pool(
        chunks, run_dir / "minirag", "minirag", threshold, min_shared_neighbors, neighborhood_prior
    )
    graph_paths["minirag"] = minirag_graph

    lexical_dir = run_dir / "lexical"
    lexical_dir.mkdir(parents=True, exist_ok=True)
    lexical_graph = lexical_dir / eval_mod.GRAPH_FILENAME
    eval_mod.build_lexical_graph(minirag_graph, lexical_graph)
    graph_paths["lexical"] = lexical_graph

    graph_paths["cra"] = build_graph_from_pool(
        chunks, run_dir / "cra", "cra", threshold, min_shared_neighbors, neighborhood_prior
    )
    graph_paths["tama"] = build_graph_from_pool(
        chunks, run_dir / "tama", "tama", threshold, min_shared_neighbors, neighborhood_prior
    )

    for method in ("minirag", "lexical", "cra", "tama"):
        res = eval_mod.evaluate_graph(graph_paths[method], gold_path)
        res["entity_list"] = eval_mod.export_entity_list(graph_paths[method], run_dir / method)
        results[method] = res
        print(
            f"  [{method:7s}] nodes={res['nodes']:4d} edges={res['edges']:4d} "
            f"gold_ent={res['gold_entities_represented']}/{res['gold_entities_total']} "
            f"mentions={res['gold_mentions_represented']:4d} "
            f"PairF1={eval_mod.format_metric(res['pairwise_f1'])} "
            f"B3F1={eval_mod.format_metric(res['b3_f1'])} "
            f"TP={res['tp']} FP={res['fp_false_merge']} FN={res['fn_missed_merge']}"
        )

    common_comp = eval_mod.evaluate_common_mentions(graph_paths, gold_path)
    payload = {
        "metadata": {
            "pool_name": pool_name,
            "source_csv": eval_mod.portable_path(csv_path),
            "tuple_column": tuple_column,
            "gold_entities": eval_mod.portable_path(gold_path),
            "threshold": threshold,
            "min_shared_neighbors": min_shared_neighbors,
            "neighborhood_prior": neighborhood_prior,
            **pool_stats,
        },
        "methods": results,
        "common_mention_comparison": common_comp,
    }
    (run_dir / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    table_lines = format_pool_tables(pool_name, pool_stats, results, common_comp)
    (run_dir / "table.md").write_text("\n".join(table_lines), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate MiniRAG, Lexical, CRA v1, and TAMA on Human vs LLM tuple pools against entities_gold.json."
    )
    parser.add_argument("--human-source", type=Path, default=DEFAULT_HUMAN_SOURCE)
    parser.add_argument("--llm-source", type=Path, default=DEFAULT_LLM_SOURCE)
    parser.add_argument("--gold-entities", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--min-shared-neighbors", type=int, default=2)
    parser.add_argument("--neighborhood-prior", type=float, default=0.20)
    parser.add_argument(
        "--reformat-only",
        action="store_true",
        help="Regenerate table.md and comparison_human_vs_llm.md from saved results.json files.",
    )
    args = parser.parse_args()

    human_dir = args.output_dir / "human-consensus-t080-n2"
    llm_dir = args.output_dir / "llm-tuples-t080-n2"

    if args.reformat_only:
        human_payload = json.loads((human_dir / "results.json").read_text(encoding="utf-8"))
        llm_payload = json.loads((llm_dir / "results.json").read_text(encoding="utf-8"))
        (human_dir / "table.md").write_text(
            "\n".join(
                format_pool_tables(
                    human_payload["metadata"]["pool_name"],
                    human_payload["metadata"],
                    human_payload["methods"],
                    human_payload["common_mention_comparison"],
                )
            ),
            encoding="utf-8",
        )
        (llm_dir / "table.md").write_text(
            "\n".join(
                format_pool_tables(
                    llm_payload["metadata"]["pool_name"],
                    llm_payload["metadata"],
                    llm_payload["methods"],
                    llm_payload["common_mention_comparison"],
                )
            ),
            encoding="utf-8",
        )
    else:
        human_payload = evaluate_pool(
            "Human Tuple Pool (dataset/entities.csv — Consensus)",
            args.human_source,
            "Consensus",
            args.gold_entities,
            human_dir,
            args.threshold,
            args.min_shared_neighbors,
            args.neighborhood_prior,
        )
        llm_payload = evaluate_pool(
            "LLM Tuple Pool (dataset/.raw/tuples.csv — gpt-4.1-mini)",
            args.llm_source,
            "tuple",
            args.gold_entities,
            llm_dir,
            args.threshold,
            args.min_shared_neighbors,
            args.neighborhood_prior,
        )

    report_lines = [
        "# So sánh Tuple Pool: Human (`entities.csv`) vs LLM (`tuples.csv`)",
        "",
        f"- **Gold inventory**: `{eval_mod.portable_path(args.gold_entities)}` (`{human_payload['methods']['minirag']['gold_entities_total']}` gold entities)",
        f"- **Tham số CRA / TAMA**: `threshold={human_payload['metadata']['threshold']:.2f}`, `min_shared_neighbors={human_payload['metadata']['min_shared_neighbors']}`, `weighted_neighborhood=True` (`prior={human_payload['metadata']['neighborhood_prior']:.2f}`)",
        "",
    ]
    report_lines.extend(
        format_pool_tables(
            "1. Tập Human Tuple Pool (`dataset/entities.csv`, cột `Consensus`)",
            human_payload["metadata"],
            human_payload["methods"],
            human_payload["common_mention_comparison"],
        )
    )
    report_lines.extend(
        format_pool_tables(
            "2. Tập LLM Tuple Pool (`dataset/.raw/tuples.csv`, cột `tuple`)",
            llm_payload["metadata"],
            llm_payload["methods"],
            llm_payload["common_mention_comparison"],
        )
    )
    report_lines.append(METRICS_SECTION_MD.strip())
    report_lines.append("")
    report_lines.append(ANALYSIS_SECTION_MD.strip())
    report_lines.append("")

    report_path = args.output_dir / "comparison_human_vs_llm.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    tex_path = args.output_dir / "comparison_human_vs_llm.tex"
    tex_path.write_text(format_latex_tables(human_payload, llm_payload), encoding="utf-8")
    print(f"\nSaved combined comparison report to {report_path} and {tex_path}")


if __name__ == "__main__":
    main()
