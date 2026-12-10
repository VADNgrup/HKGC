# Wiki-dataset

Kéo bài Wikipedia (bản sửa đổi **mới nhất**, chỉ text) thành JSON có cấu trúc, kèm `meta.csv` tổng hợp.
Dùng cho nghiên cứu knowledge conflict.

## Cài đặt

```bash
uv venv && uv pip install mwparserfromhell requests
```

## Chạy

Tất cả lệnh chạy trong thư mục `H-DKGC/`.

### 1. Full pipeline: kéo cả danh sách

```bash
.venv/bin/python fetch_wiki.py --list page_list.md --out dataset
```

Kết quả:

```
dataset/
├── articles/<lang>_<page_id>.json   # nội dung: page_id, sections, refs (+ infoboxes). Vd vi_136946.json
├── meta.csv                         # TOÀN BỘ metadata, mỗi bài một dòng, chỉ giá trị đơn
└── progress.tsv                     # nhật ký: ok / missing / error
```

- **Chạy lại được (resumable):** bài đã `ok` hoặc `missing` sẽ bị bỏ qua, bài `error` được thử lại.
- **JSON chỉ giữ `page_id`** (khoá để tham chiếu) cùng nội dung; metadata còn lại (tiêu đề, revision, categories...) nằm trong `meta.csv`, nối qua `page_id` hoặc cột `json_path`. `page_id` chỉ duy nhất trong từng wiki, nên khoá đầy đủ là (`lang`, `page_id`); `lang` có trong tên file và trong `meta.csv`. Vì vậy `meta.csv` là nguồn duy nhất của metadata: đừng xoá nó, và đừng chép JSON đi riêng.
- `meta.csv` được cập nhật sau **từng bài** (chạy dở rồi dừng vẫn không mất).
- Ngôn ngữ lấy từ dòng `# https://xx.wikipedia.org/...` đầu `page_list.md`, hoặc đặt bằng `--lang`.

### 2. Một bài

```bash
.venv/bin/python fetch_wiki.py "https://vi.wikipedia.org/wiki/Hồ_Chí_Minh" out.json
```

Ra `out.json` (nội dung) và `out.meta.csv` (một dòng metadata).

### 3. Tính lại các cột đếm trong meta.csv

```bash
.venv/bin/python fetch_wiki.py --meta-only --out dataset
```

Tính lại các cột đếm và `json_sha256` từ các JSON hiện có (dùng khi sửa cách đếm). Các cột metadata gốc (id, revision, categories...) giữ nguyên từ `meta.csv` vì JSON không còn chứa chúng. Dòng nào mất JSON bị bỏ, JSON nào không có dòng meta sẽ được cảnh báo (kéo lại bài đó để khôi phục).

## Tuỳ chọn

| Cờ | Tác dụng |
|---|---|
| `--list FILE` | kéo mọi tiêu đề trong file (xem định dạng bên dưới) |
| `--out DIR` | thư mục đầu ra cho `--list` / `--meta-only` (mặc định `dataset`) |
| `--lang xx` | ghi đè ngôn ngữ (mặc định đọc từ header của list, không có thì `vi`) |
| `--infobox` | thêm `infoboxes[]` vào JSON (mặc định **tắt**: infobox bị bỏ khỏi text) |
| `--keep-raw` | lưu thêm wikitext gốc `.raw.wikitext.gz` (mặc định không lưu) |
| `--delay S` | giây nghỉ giữa các trang (mặc định 1) |
| `--limit N` | chỉ N tiêu đề đầu, dùng để chạy thử |
| `--force` | kéo lại cả các bài đã xong |
| `--meta-only` | tính lại các cột đếm trong `meta.csv` từ JSON |

## Định dạng `page_list.md`

```
# https://vi.wikipedia.org/wiki/...      <- dòng '#': lấy ngôn ngữ từ đây
- Trận Bạch Đằng (938)                   <- mỗi dòng '- ' là một tên trang thật
- Chiến dịch Điện Biên Phủ
```

Phải là **tên trang thật**. Chữ hiển thị của link và link đỏ (trang chưa tồn tại) sẽ bị ghi `missing`. Redirect thì tự được theo.

## Các cột của `meta.csv`

| Nhóm | Cột |
|---|---|
| Định danh | `page_id, lang, title, url, wikidata_id, description` |
| Phiên bản | `revision_id, revision_timestamp, fetched_at, categories` |
| Kích thước | `text_chars, n_sections` |
| Nguồn dẫn | `n_refs, n_refs_academic, n_refs_news, n_refs_book, n_refs_web` |
| Khác | `n_links, n_infoboxes` |
| Tái lập | `json_path, json_sha256` |

Ghi chú:
- Loại nguồn dẫn: `academic` nếu có `doi/pmid/pmc/arxiv` hoặc là cite journal/conference/thesis; sau đó `news` > `book` > `web` > còn lại là "other". Mỗi ref thuộc đúng một loại; số ref "other" = `n_refs` trừ bốn cột còn lại.
- `n_infoboxes` để trống khi chạy không có `--infobox` (nghĩa là *chưa trích*, không phải *không có*).
- `text_chars` không tính các marker `[ref:N]`; `n_links` là số lần xuất hiện của wikilink.
- `categories`: tất cả category của bài (không tính category ẩn), nối bằng dấu `;` trong một ô. Muốn tách: `s.split(";")`.
- `meta.csv` mã hoá UTF-8 có BOM, mọi ô đều có dấu nháy kép.

## Lưu ý

- Chỉ gọi API đọc của Wikipedia, có tự thử lại khi bị 429/503. Đừng giảm `--delay` quá thấp.
- Không lưu wikitext gốc theo mặc định; bài có thể truy lại bằng `revision_id`.
- Nội dung Wikipedia theo giấy phép **CC BY-SA 4.0**: dataset công bố phải giữ cùng giấy phép và ghi nguồn.
