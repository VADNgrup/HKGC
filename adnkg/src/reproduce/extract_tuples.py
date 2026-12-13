"""Two-stage historical (S, R, O, t_start, t_end) tuple extraction and cleanup pipeline."""

import argparse
import asyncio
import csv
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openpyxl
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

DEFAULT_INPUT = Path(r"d:\KPPTMXH\movie-prj\HKGC\adnkg\dataset\.raw\paragraph.xlsx")
DEFAULT_OUTPUT = Path(r"d:\KPPTMXH\movie-prj\HKGC\adnkg\output\paragraph_tuples_gpt41_mini.csv")
DEFAULT_ENV_FILE = Path(r"d:\KPPTMXH\movie-prj\HKGC\adnkg\src\.env")

UNKNOWN_TIME_TOKENS = frozenset(
    {"", "?", "none", "null", "unknown", "n/a", "na", "không rõ", "khong ro", "-"}
)
INVALID_ENTITY_TOKENS = UNKNOWN_TIME_TOKENS

TUPLE_JSON_SCHEMA: Dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "historical_tuple_extraction",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "tuples": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "subject": {"type": "string"},
                            "relation": {"type": "string"},
                            "object": {"type": "string"},
                            "t_start": {"type": "string"},
                            "t_end": {"type": "string"},
                        },
                        "required": ["subject", "relation", "object", "t_start", "t_end"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["tuples"],
            "additionalProperties": False,
        },
    },
}

EXTRACT_SYSTEM_PROMPT = """Bạn là chuyên gia trích xuất tri thức lịch sử Việt Nam dưới dạng các bộ 5 (tuples):
(subject, relation, object, t_start, t_end).

Nhiệm vụ: Đọc chủ đề (chỉ dùng để giải nghĩa đại từ/tham chiếu) và đoạn văn, sau đó trích xuất TẤT CẢ các sự kiện, hành động và quan hệ sự thật có trong đoạn văn.

Quy tắc bắt buộc:
1. Thực thể cụ thể (Specific Entities) và KHÔNG để trống/dấu `?`:
   - Cả `subject` (S) và `object` (O) phải là thực thể cụ thể, rõ ràng, không mơ hồ; TUYỆT ĐỐI KHÔNG xuất tuple nếu không có `object` hoặc để `object` là `?`.
   - Bắt buộc giải tham chiếu các đại từ hoặc cụm từ chỉ định (ví dụ: "ông", "bà", "họ", "nó", "tại đây", "nơi này", "phong trào này", "chiến dịch đó", "lúc bấy giờ", ...) thành tên thực thể cụ thể từ ngữ cảnh đoạn văn hoặc chủ đề.

2. Tách thực thể ghép và tách địa điểm lồng trong `object` (Atomic Entities — KHÔNG gộp danh sách hay lồng `... tại/ở ...`):
   - `subject` và `object` KHÔNG BAO GIỜ được là một chuỗi nhiều thực thể nối nhau bằng dấu phẩy, "và", "hay", "hoặc", "cùng", "cũng như".
   - Nếu một câu liệt kê nhiều thực thể cho cùng quan hệ, PHẢI tách thành nhiều tuple riêng biệt.
   - Ví dụ mẫu 1: nếu câu nói quân đội tiến qua "Hà Giang, Bắc Giang và Bắc Ninh", phải tách thành 3 tuple riêng biệt với `object` lần lượt là "Hà Giang", "Bắc Giang", và "Bắc Ninh". Tương tự, nếu nhiều chủ thể cùng thực hiện một hành động, cũng phải tách thành từng tuple theo từng `subject`.
   - KHÔNG để `object` có dạng `<đối tượng> tại <địa điểm>` hay `<đối tượng> ở <địa điểm>`; phải tách thành 2 tuple riêng giữ nguyên `t_start`, `t_end`: `(S, R, O1, t_start, t_end)` và `(O1, bị/được <R> tại, <địa điểm>, t_start, t_end)`.
   - Ví dụ mẫu 2: `(Quần chúng, phá, kho thóc của Nhật tại Bắc Giang, ?, ?)` phải tách thành `(Quần chúng, phá, kho thóc của Nhật, ?, ?)` và `(kho thóc của Nhật, bị phá tại, Bắc Giang, ?, ?)`.

3. Quan hệ (Relation R):
   - `relation` là động từ chính hoặc cụm động từ/quan hệ ngắn gọn bằng tiếng Việt thể hiện S tác động lên hoặc liên quan đến O (ví dụ: "phát động", "thành lập tại", "diễn ra tại", "tấn công", "ký kết", "lãnh đạo", "chiếm giữ", "có mục tiêu", ...).

4. Thời gian (`t_start`, `t_end`):
   - Có đủ ngày, tháng, năm -> định dạng `dd/mm/yyyy` (có số 0 ở đầu nếu < 10, ví dụ `02/09/1945`).
   - Chỉ có tháng và năm -> định dạng `mm/yyyy` (ví dụ `08/1945`), tuyệt đối không tự bịa ngày.
   - Chỉ có năm -> định dạng `yyyy` (ví dụ `1945`), tuyệt đối không tự bịa ngày hoặc tháng.
   - Sự kiện xảy ra tại một mốc thời gian đơn lẻ -> đặt cả `t_start` và `t_end` bằng cùng giá trị đó.
   - Sự kiện kéo dài từ A đến B -> `t_start` = A, `t_end` = B.
   - Chỉ biết mốc bắt đầu (ví dụ "từ năm 1945") -> `t_start` = `1945`, `t_end` = `?`.
   - Chỉ biết mốc kết thúc (ví dụ "đến năm 1930") -> `t_start` = `?`, `t_end` = `1930`.
   - Không có thông tin thời gian rõ ràng -> đặt cả `t_start` và `t_end` là `?`.

5. Đầy đủ, trung thực và sạch định dạng:
   - Trích xuất hết mọi sự kiện/quan hệ xuất hiện xuyên suốt các câu trong đoạn văn; không suy diễn hay bịa thông tin ngoài văn bản.
   - Tránh dùng dấu phẩy bên trong `subject`, `relation`, `object` (trừ khi bắt buộc là dấu thập phân kiểu Việt Nam như `1,8%`)."""

SPLIT_SYSTEM_PROMPT = """Bạn là chuyên gia chuẩn hóa tuple tri thức lịch sử tiếng Việt dạng:
(subject, relation, object, t_start, t_end).

Nhiệm vụ: Nhận một tuple có khả năng chứa cụm địa điểm lồng trong `object` (dạng `... tại <địa điểm>` hoặc `... ở <địa điểm>`) cùng đoạn văn gốc để hiểu ngữ cảnh. Nếu `object` chứa một thực thể/sự việc kèm địa điểm, hãy TÁCH thành các tuple nguyên tử theo đúng quy tắc sau:

1. Quy tắc tách `<O1> tại <địa điểm L>` hoặc `<O1> ở <địa điểm L>`:
   - Tách thành 2 tuple cùng giữ nguyên `t_start` và `t_end` của tuple gốc:
     1) (S, R, O1, t_start, t_end)
     2) (O1, <quan hệ bị động hoặc vị trí có "tại" phù hợp với R>, L, t_start, t_end)
   - Ví dụ chuẩn:
     - Đầu vào: (Quần chúng, phá, kho thóc của Nhật tại Bắc Giang, ?, ?)
     - Đầu ra:
       1) (Quần chúng, phá, kho thóc của Nhật, ?, ?)
       2) (kho thóc của Nhật, bị phá tại, Bắc Giang, ?, ?)

2. Chọn quan hệ cho tuple thứ 2 sao cho tự nhiên, chính xác theo ngữ nghĩa của R:
   - Nếu R là hành động chủ động tác động lên O1 (như "phá", "treo", "chiếm đóng", "chiếm đoạt", "chiếm", "đánh hỏng", "phá hủy", "thu giữ", "tập kích", "đưa đi đày", "đốt phá", "phục kích", ...): dùng dạng bị động + tại/ở, ví dụ `bị phá tại`, `được treo tại`, `bị chiếm đóng tại`, `bị chiếm đoạt tại`, `bị đánh hỏng tại`, `bị phá hủy tại`, `bị thu giữ tại`, `bị tập kích tại`, `bị đưa đi đày tại`, `bị đốt phá tại`, `bị phục kích tại`.
   - Nếu R là trạng thái, sở hữu, chỉ huy, thuộc về hoặc sự kiện (như "có", "thuộc", "là", "giữ chức", "chỉ huy", "xây dựng", ...): dùng quan hệ vị trí phù hợp, ví dụ `đóng tại`, `nằm tại`, `hoạt động tại`, `tập trung tại`, `diễn ra tại`, `tồn tại tại`, `được xây dựng tại`.

3. Lưu ý đặc biệt:
   - Giữ nguyên tuyệt đối `t_start` và `t_end` từ tuple gốc cho các tuple tách ra.
   - Không bao giờ để `?` hoặc rỗng ở `subject`, `relation`, `object`.
   - Không để sót `... tại <địa điểm>` hoặc `... ở <địa điểm>` trong `object` khi có thể tách được thành thực thể + địa điểm riêng.
   - Chỉ giữ nguyên tuple gốc (không tách) nếu cụm từ chứa "tại"/"ở" là một cụm cố định/tên văn bản không thể tách thành địa điểm riêng (ví dụ: `"các nguồn tiếp tế tại chỗ"`, hoặc tiêu đề văn bản chính thức).
   - Không gộp nhiều thực thể thành danh sách trong `subject` hay `object`."""


def clean_field(value: Any) -> str:
    """Collapses internal whitespace and newlines into single spaces."""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def normalize_time(value: Any) -> str:
    """Normalizes time strings to dd/mm/yyyy, mm/yyyy, yyyy, or '?'."""
    text = clean_field(value)
    if text.lower() in UNKNOWN_TIME_TOKENS:
        return "?"

    m = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", text)
    if m:
        day, month, year = int(m.group(1)), int(m.group(2)), m.group(3)
        return f"{day:02d}/{month:02d}/{year}"

    m = re.fullmatch(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})", text)
    if m:
        year, month, day = m.group(1), int(m.group(2)), int(m.group(3))
        return f"{day:02d}/{month:02d}/{year}"

    m = re.fullmatch(r"(\d{1,2})[/-](\d{4})", text)
    if m:
        month, year = int(m.group(1)), m.group(2)
        return f"{month:02d}/{year}"

    m = re.fullmatch(r"(\d{4})[/-](\d{1,2})", text)
    if m:
        year, month = m.group(1), int(m.group(2))
        return f"{month:02d}/{year}"

    m = re.fullmatch(r"(\d{4})", text)
    if m:
        return m.group(1)

    return text


def classify_time_format(value: str) -> str:
    """Categorizes a normalized time string for reporting."""
    if value == "?":
        return "?"
    if re.fullmatch(r"\d{2}/\d{2}/\d{4}", value):
        return "dd/mm/yyyy"
    if re.fullmatch(r"\d{2}/\d{4}", value):
        return "mm/yyyy"
    if re.fullmatch(r"\d{4}", value):
        return "yyyy"
    return "other"


def is_valid_sro(subject: str, relation: str, object_: str) -> bool:
    """Returns True when S, R, and O are all non-empty and not placeholder tokens."""
    return (
        subject.lower() not in INVALID_ENTITY_TOKENS
        and relation.lower() not in INVALID_ENTITY_TOKENS
        and object_.lower() not in INVALID_ENTITY_TOKENS
    )


def needs_location_split(obj: str) -> bool:
    """Returns True if O contains standalone 'tại' or 'ở'."""
    return bool(re.search(r"\b(tại|ở)\b", obj, flags=re.IGNORECASE))


def postprocess_tuples(
    raw_tuples: List[Dict[str, Any]],
    fixed_time: Optional[Tuple[str, str]] = None,
) -> List[Dict[str, str]]:
    """Normalizes fields, drops missing/placeholder S/R/O, and deduplicates preserving order."""
    cleaned: List[Dict[str, str]] = []
    seen = set()
    for item in raw_tuples:
        subj = clean_field(item.get("subject"))
        rel = clean_field(item.get("relation"))
        obj = clean_field(item.get("object"))
        if not is_valid_sro(subj, rel, obj):
            continue
        if fixed_time is not None:
            t_start, t_end = fixed_time
        else:
            t_start = normalize_time(item.get("t_start"))
            t_end = normalize_time(item.get("t_end"))
        key = (subj, rel, obj, t_start, t_end)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(
            {
                "subject": subj,
                "relation": rel,
                "object": obj,
                "t_start": t_start,
                "t_end": t_end,
            }
        )
    return cleaned


def format_tuples_text(tuples: List[Dict[str, str]]) -> str:
    """Formats tuples as '(S, R, O, t_start, t_end)' joined by newlines."""
    return "\n".join(
        f"({t['subject']}, {t['relation']}, {t['object']}, {t['t_start']}, {t['t_end']})"
        for t in tuples
    )


def parse_tuple_cell(cell_text: str) -> List[Dict[str, str]]:
    """Parses '(S, R, O, t_start, t_end)' lines from an existing CSV cell."""
    parsed: List[Dict[str, str]] = []
    for raw_line in (cell_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not (line.startswith("(") and line.endswith(")")):
            raise ValueError(f"Malformed tuple line: {line}")
        inner = line[1:-1]
        head, t_start, t_end = [p.strip() for p in inner.rsplit(",", 2)]
        sro_parts = [p.strip() for p in head.split(",", 2)]
        if len(sro_parts) != 3:
            raise ValueError(f"Cannot parse S, R, O from line: {line}")
        subj, rel, obj = sro_parts
        parsed.append(
            {
                "subject": clean_field(subj),
                "relation": clean_field(rel),
                "object": clean_field(obj),
                "t_start": normalize_time(t_start),
                "t_end": normalize_time(t_end),
            }
        )
    return parsed


def load_paragraphs(input_path: Path, limit: Optional[int] = None) -> List[Tuple[int, str, str]]:
    """Loads (row_idx, ref_url, paragraph) rows exclusively from paragraph.xlsx."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    wb = openpyxl.load_workbook(input_path, read_only=True, data_only=True)
    try:
        ws = wb[wb.sheetnames[0]]
        rows_iter = ws.iter_rows(values_only=True)
        header = next(rows_iter, None)
        if not header or len(header) < 2:
            raise ValueError(f"Unexpected header in {input_path}: {header}")
        col0 = str(header[0] or "").strip()
        col1 = str(header[1] or "").strip()
        if col0 != "ref_url" or col1 != "Paragraph":
            raise ValueError(
                f"Expected header ['ref_url', 'Paragraph'] in {input_path}, got {[col0, col1]}"
            )

        rows: List[Tuple[int, str, str]] = []
        for idx, row in enumerate(rows_iter):
            ref_url = "" if row[0] is None else str(row[0])
            paragraph = "" if len(row) < 2 or row[1] is None else str(row[1])
            if not ref_url.strip() and not paragraph.strip():
                continue
            rows.append((idx, ref_url, paragraph))
            if limit is not None and len(rows) >= limit:
                break
        return rows
    finally:
        wb.close()


def load_checkpoint(checkpoint_path: Path) -> Dict[int, Dict[str, Any]]:
    """Loads previously completed Stage 1 rows keyed by row_idx."""
    records: Dict[int, Dict[str, Any]] = {}
    if not checkpoint_path.is_file():
        return records
    with checkpoint_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records[int(rec["row_idx"])] = rec
    return records


async def _call_structured_llm(
    client: AsyncOpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    semaphore: asyncio.Semaphore,
    context_label: str,
    max_retries: int = 5,
) -> List[Dict[str, Any]]:
    """Calls OpenAI chat completions with strict JSON schema and exponential backoff."""
    last_error: Optional[Exception] = None
    async with semaphore:
        for attempt in range(1, max_retries + 1):
            try:
                response = await client.chat.completions.create(
                    model=model,
                    temperature=0,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format=TUPLE_JSON_SCHEMA,
                )
                content = response.choices[0].message.content
                if not content:
                    raise ValueError(f"Empty response content ({context_label})")
                parsed = json.loads(content)
                return parsed.get("tuples", [])
            except (
                RateLimitError,
                APITimeoutError,
                APIConnectionError,
                json.JSONDecodeError,
                ValueError,
            ) as exc:
                last_error = exc
            except APIStatusError as exc:
                if exc.status_code >= 500 or exc.status_code == 429:
                    last_error = exc
                else:
                    raise

            if attempt < max_retries:
                await asyncio.sleep(min(30.0, 2.0 ** (attempt - 1)))

    raise RuntimeError(f"{context_label} failed after {max_retries} attempts: {last_error}")


async def extract_one_row(
    client: AsyncOpenAI,
    model: str,
    row_idx: int,
    ref_url: str,
    paragraph: str,
    semaphore: asyncio.Semaphore,
) -> Dict[str, Any]:
    """Stage 1: extracts raw tuples from one paragraph."""
    user_prompt = (
        f"Chủ đề (ngữ cảnh tham chiếu): {ref_url.strip()}\n"
        f"Đoạn văn:\n{paragraph.strip()}\n\n"
        "Hãy trích xuất toàn bộ các tuple (subject, relation, object, t_start, t_end) từ đoạn văn trên."
    )
    raw_tuples = await _call_structured_llm(
        client, model, EXTRACT_SYSTEM_PROMPT, user_prompt, semaphore, f"extract row {row_idx}"
    )
    tuples = postprocess_tuples(raw_tuples)
    return {
        "row_idx": row_idx,
        "ref_url": ref_url,
        "Paragraph": paragraph,
        "tuples": tuples,
    }


async def split_tuple_via_llm(
    client: AsyncOpenAI,
    model: str,
    tuple_item: Dict[str, str],
    paragraph: str,
    semaphore: asyncio.Semaphore,
) -> List[Dict[str, str]]:
    """Stage 2: splits location-embedded O ('... tại/ở ...') into atomic tuples."""
    orig_line = (
        f"({tuple_item['subject']}, {tuple_item['relation']}, {tuple_item['object']}, "
        f"{tuple_item['t_start']}, {tuple_item['t_end']})"
    )
    user_prompt = (
        f"Đoạn văn ngữ cảnh:\n{paragraph.strip()}\n\n"
        f"Tuple cần kiểm tra và tách nếu có địa điểm trong object:\n{orig_line}\n\n"
        "Hãy trả về danh sách tuples sau khi chuẩn hóa."
    )
    raw_out = await _call_structured_llm(
        client, model, SPLIT_SYSTEM_PROMPT, user_prompt, semaphore, f"split {orig_line}"
    )
    cleaned = postprocess_tuples(
        raw_out, fixed_time=(tuple_item["t_start"], tuple_item["t_end"])
    )
    return cleaned if cleaned else [tuple_item]


async def run_location_split_stage(
    client: AsyncOpenAI,
    model: str,
    rows_data: List[Tuple[str, str, List[Dict[str, str]]]],
    concurrency: int,
) -> Tuple[List[Tuple[str, str, List[Dict[str, str]]]], Dict[str, int]]:
    """Filters invalid S/R/O, splits location-embedded O via LLM, and deduplicates per row."""
    total_before = 0
    dropped_invalid = 0
    valid_rows: List[Tuple[str, str, List[Dict[str, str]]]] = []
    split_jobs: List[Tuple[int, int, Dict[str, str], str]] = []

    for r_idx, (ref_url, paragraph, tuples) in enumerate(rows_data):
        total_before += len(tuples)
        valid_for_row: List[Dict[str, str]] = []
        for t in tuples:
            if not is_valid_sro(t["subject"], t["relation"], t["object"]):
                dropped_invalid += 1
                continue
            t_pos = len(valid_for_row)
            valid_for_row.append(t)
            if needs_location_split(t["object"]):
                split_jobs.append((r_idx, t_pos, t, paragraph))
        valid_rows.append((ref_url, paragraph, valid_for_row))

    replacements: Dict[Tuple[int, int], List[Dict[str, str]]] = {}
    if split_jobs:
        print(f"Stage 2: splitting {len(split_jobs)} location-embedded tuples...", flush=True)
        semaphore = asyncio.Semaphore(concurrency)

        async def _run_job(r_idx: int, t_pos: int, item: Dict[str, str], para: str):
            return r_idx, t_pos, await split_tuple_via_llm(client, model, item, para, semaphore)

        tasks = [
            asyncio.create_task(_run_job(r_idx, t_pos, item, para))
            for r_idx, t_pos, item, para in split_jobs
        ]
        done = 0
        for fut in asyncio.as_completed(tasks):
            r_idx, t_pos, res = await fut
            replacements[(r_idx, t_pos)] = res
            done += 1
            if done % 30 == 0 or done == len(tasks):
                print(f"Stage 2 progress: {done}/{len(tasks)}", flush=True)

    final_rows: List[Tuple[str, str, List[Dict[str, str]]]] = []
    remaining_loc_in_o = 0
    for r_idx, (ref_url, paragraph, valid_for_row) in enumerate(valid_rows):
        expanded: List[Dict[str, str]] = []
        for t_pos, orig_t in enumerate(valid_for_row):
            if (r_idx, t_pos) in replacements:
                expanded.extend(replacements[(r_idx, t_pos)])
            else:
                expanded.append(orig_t)
        deduped = postprocess_tuples(expanded)
        remaining_loc_in_o += sum(1 for t in deduped if needs_location_split(t["object"]))
        final_rows.append((ref_url, paragraph, deduped))

    stats = {
        "before": total_before,
        "dropped_invalid": dropped_invalid,
        "split_candidates": len(split_jobs),
        "remaining_loc_in_o": remaining_loc_in_o,
    }
    return final_rows, stats


def write_output_csv(
    output_path: Path,
    rows_data: List[Tuple[str, str, List[Dict[str, str]]]],
) -> None:
    """Atomically writes final CSV with columns ref_url, Paragraph, tuple."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp.csv")
    with tmp_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ref_url", "Paragraph", "tuple"])
        for ref_url, paragraph, tuples in rows_data:
            writer.writerow([ref_url, paragraph, format_tuples_text(tuples)])
    tmp_path.replace(output_path)


def print_summary(
    output_path: Path,
    rows_data: List[Tuple[str, str, List[Dict[str, str]]]],
    stage2_stats: Optional[Dict[str, int]] = None,
) -> None:
    """Prints final tuple counts, empty row checks, and time format breakdown."""
    tuple_counts = [len(tuples) for _, _, tuples in rows_data]
    empty_rows = sum(1 for c in tuple_counts if c == 0)
    total_tuples = sum(tuple_counts)
    time_fmt_counts: Counter = Counter()
    for _, _, tuples in rows_data:
        for t in tuples:
            time_fmt_counts[classify_time_format(t["t_start"])] += 1
            time_fmt_counts[classify_time_format(t["t_end"])] += 1

    print(f"Saved CSV: {output_path}", flush=True)
    print(
        f"Summary: rows={len(rows_data)}, empty_rows={empty_rows}, total_tuples={total_tuples}, "
        f"min={min(tuple_counts) if tuple_counts else 0}, "
        f"avg={total_tuples / len(rows_data):.2f}, "
        f"max={max(tuple_counts) if tuple_counts else 0}",
        flush=True,
    )
    if stage2_stats is not None:
        print(f"Stage 2 stats: {stage2_stats}", flush=True)
    print(f"Time formats (t_start + t_end): {dict(time_fmt_counts)}", flush=True)


async def run_pipeline(args: argparse.Namespace) -> None:
    load_dotenv(args.env_file, override=True)
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip() or "https://api.openai.com/v1"
    model = args.model or os.getenv("LLM_MODEL", "").strip() or "gpt-4.1-mini"
    if not api_key:
        raise ValueError(f"Missing LLM_API_KEY in {args.env_file}")

    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=120.0)
    try:
        if args.clean_only is not None:
            with args.clean_only.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                if reader.fieldnames != ["ref_url", "Paragraph", "tuple"]:
                    raise ValueError(f"Unexpected CSV columns: {reader.fieldnames}")
                rows_data = [
                    (r["ref_url"], r["Paragraph"], parse_tuple_cell(r["tuple"]))
                    for r in reader
                ]
            output_path = args.output if args.output != DEFAULT_OUTPUT else args.clean_only
            print(
                f"Clean-only mode: {len(rows_data)} rows from {args.clean_only} "
                f"(model={model}, concurrency={args.concurrency})",
                flush=True,
            )
            final_rows, stage2_stats = await run_location_split_stage(
                client, model, rows_data, args.concurrency
            )
            write_output_csv(output_path, final_rows)
            print_summary(output_path, final_rows, stage2_stats)
            return

        rows = load_paragraphs(args.input, limit=args.limit)
        total_rows = len(rows)
        checkpoint_path = args.checkpoint or args.output.with_suffix(".checkpoint.jsonl")
        print(f"Loaded {total_rows} rows from {args.input}", flush=True)
        print(f"Using model={model}, base_url={base_url}, concurrency={args.concurrency}", flush=True)

        if args.overwrite and checkpoint_path.is_file():
            checkpoint_path.unlink()

        records = load_checkpoint(checkpoint_path)
        if records:
            print(f"Resuming Stage 1 from checkpoint: {len(records)} rows completed", flush=True)

        pending = [row for row in rows if row[0] not in records]
        if pending:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            semaphore = asyncio.Semaphore(args.concurrency)
            tasks = [
                asyncio.create_task(
                    extract_one_row(client, model, row_idx, ref_url, paragraph, semaphore)
                )
                for row_idx, ref_url, paragraph in pending
            ]
            completed_now = 0
            with checkpoint_path.open("a", encoding="utf-8") as ckpt_fh:
                for fut in asyncio.as_completed(tasks):
                    rec = await fut
                    records[rec["row_idx"]] = rec
                    ckpt_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    ckpt_fh.flush()
                    completed_now += 1
                    total_done = len(records)
                    if total_done % 20 == 0 or completed_now == len(pending):
                        print(f"Stage 1 progress: {total_done}/{total_rows} rows completed", flush=True)

        stage1_rows = [
            (ref_url, paragraph, postprocess_tuples(records[row_idx]["tuples"]))
            for row_idx, ref_url, paragraph in rows
        ]

        stage2_stats: Optional[Dict[str, int]] = None
        if args.skip_location_split:
            final_rows = stage1_rows
        else:
            final_rows, stage2_stats = await run_location_split_stage(
                client, model, stage1_rows, args.concurrency
            )

        write_output_csv(args.output, final_rows)
        if not args.keep_checkpoint and checkpoint_path.is_file():
            checkpoint_path.unlink()
        print_summary(args.output, final_rows, stage2_stats)
    finally:
        await client.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract and clean (S, R, O, t_start, t_end) tuples from paragraph.xlsx."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-checkpoint", action="store_true")
    parser.add_argument("--skip-location-split", action="store_true")
    parser.add_argument(
        "--clean-only",
        type=Path,
        default=None,
        help="Run only Stage 2 (missing-O removal + location split + dedup) on an existing CSV.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(run_pipeline(parse_args()))
