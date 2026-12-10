"""Fetch latest Wikipedia articles from page_list.md and save as Markdown + metadata CSV.

Reuses API & wikitext parsing from fetch_wiki.py.

Usage:
  Single article:
    .venv/bin/python fetch_markdown.py "https://vi.wikipedia.org/wiki/Trận_Bạch_Đằng_(938)" --out dataset_md

  Full list:
    .venv/bin/python fetch_markdown.py --list page_list.md --out dataset_md --infobox

Output layout:
  <out>/
    articles/<lang>_<page_id>.md   # latest article content in Markdown (with [^N] citation footnotes)
    meta.csv                       # metadata: page_id, title, revision_id (version), revision_timestamp, crawled_at, ...
    progress.tsv                   # resumable log: ok / missing / error
"""
import argparse
import csv
import gzip
import hashlib
import os
import re
import time
from datetime import datetime, timezone

import fetch_wiki as fw

META_COLS = [
    "page_id", "lang", "title", "url", "wikidata_id", "description",
    "revision_id", "revision_timestamp", "revision_user", "revision_comment",
    "crawled_at", "categories", "text_chars", "n_sections", "n_refs",
    "n_infoboxes", "md_path", "md_sha256",
]


def format_ref(r):
    """Format a parsed ref dict into a readable single-line citation string."""
    if r.get("parts"):
        return " ; ".join(format_ref(p) for p in r["parts"])
    if r.get("short"):
        s = r["short"]
        parts = [x for x in (s.get("authors"), s.get("year"), f"p. {s['page']}" if s.get("page") else None) if x]
        return ", ".join(parts)
    if r.get("text"):
        txt = r["text"]
        if r.get("url") and r["url"] not in txt:
            txt += f" ({r['url']})"
        return txt
    bits = []
    if r.get("authors"):
        bits.append(r["authors"])
    if r.get("title"):
        bits.append(f'"{r["title"]}"')
    if r.get("journal_or_site"):
        bits.append(f"*{r['journal_or_site']}*")
    if r.get("date"):
        bits.append(f"({r['date']})")
    if r.get("doi"):
        bits.append(f"doi:{r['doi']}")
    if r.get("url"):
        bits.append(r["url"])
    return " ".join(bits) or "(empty reference)"


def to_md_refs(text):
    """Convert [ref:N] markers to standard Markdown footnotes [^N]."""
    return re.sub(r"\[ref:(\d+)\]", r"[^\1]", text)


def render_table_md(table):
    rows = table.get("rows") or []
    if not rows:
        return ""
    ncols = max(len(r) for r in rows)
    norm = [r + [""] * (ncols - len(r)) for r in rows]
    esc = lambda s: to_md_refs(s).replace("|", "\\|").replace("\n", " ")
    lines = []
    if table.get("caption"):
        lines.append(f"*{to_md_refs(table['caption'])}*\n")
    lines.append("| " + " | ".join(esc(c) for c in norm[0]) + " |")
    lines.append("| " + " | ".join("---" for _ in range(ncols)) + " |")
    for row in norm[1:]:
        lines.append("| " + " | ".join(esc(c) for c in row) + " |")
    return "\n".join(lines)


def render_infobox_md(ib):
    lines = [f"### Infobox: {ib.get('type') or ib.get('template', '')}"]
    lines.append("| Field | Value |")
    lines.append("| --- | --- |")
    for k, v in (ib.get("fields") or {}).items():
        val = to_md_refs(v["text"]).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {k} | {val} |")
    for grp in ib.get("groups") or []:
        gid = grp.get("group", "")
        for k, v in grp.items():
            if k == "group":
                continue
            val = to_md_refs(v["text"]).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {k} ({gid}) | {val} |")
    return "\n".join(lines)


def render_markdown(title, sections, refs, infoboxes=None):
    """Render parsed Wikipedia article into clean Markdown with [^N] footnotes."""
    out = [f"# {title}"]

    if infoboxes:
        for ib in infoboxes:
            out.append(render_infobox_md(ib))

    for sec in sections:
        lvl = sec["level"]
        if lvl > 0:
            hashes = "#" * min(lvl, 6)
            out.append(f"{hashes} {sec['title']}")
        if sec.get("text"):
            out.append(to_md_refs(sec["text"]))
        for tb in sec.get("tables") or []:
            md_tb = render_table_md(tb)
            if md_tb:
                out.append(md_tb)

    if refs:
        out.append("## References")
        fn_lines = [f"[^{r['id']}]: {format_ref(r)}" for r in refs]
        out.append("\n".join(fn_lines))

    return "\n\n".join(out).strip() + "\n"


def fetch_article_md(lang, title, infobox=False):
    """Fetch latest revision and build (meta_info, md_text, raw_wikitext)."""
    page, rev = fw.fetch_page(lang, title)
    raw = rev["slots"]["main"]["content"]
    sections, refs, infoboxes = fw.build(raw, infobox=infobox)
    md_text = render_markdown(page["title"], sections, refs, infoboxes if infobox else None)

    crawled_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    text_chars = sum(len(re.sub(r"\[ref:\d+\]", "", s["text"])) for s in sections)
    info = {
        "page_id": page["pageid"],
        "lang": lang,
        "title": page["title"],
        "url": f"https://{lang}.wikipedia.org/wiki/{page['title'].replace(' ', '_')}",
        "wikidata_id": page.get("pageprops", {}).get("wikibase_item") or "",
        "description": (page.get("terms", {}) or {}).get("description", [None])[0] or "",
        "revision_id": rev["revid"],
        "revision_timestamp": rev["timestamp"],
        "revision_user": rev.get("user") or "",
        "revision_comment": rev.get("comment") or "",
        "crawled_at": crawled_at,
        "categories": fw.CAT_SEP.join(fw.CAT_NS.sub("", c["title"]).strip() for c in page.get("categories", [])),
        "text_chars": text_chars,
        "n_sections": len(sections),
        "n_refs": len(refs),
        "n_infoboxes": len(infoboxes) if infobox else "",
    }
    return info, md_text, raw


def write_text_atomic(text, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = text.encode("utf-8")
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)
    return hashlib.sha256(data).hexdigest()


def read_meta(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["md_path"]: r for r in csv.DictReader(f)}


def write_meta(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=META_COLS, quoting=csv.QUOTE_ALL,
                           lineterminator="\n", extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))
    os.replace(path + ".tmp", path)


def run_pipeline(list_path, out_dir, lang=None, infobox=False, keep_raw=False, delay=1.0, limit=None, force=False):
    lang, titles = fw.read_titles(list_path, lang)
    if limit:
        titles = titles[:limit]
    os.makedirs(out_dir, exist_ok=True)
    prog_path = os.path.join(out_dir, "progress.tsv")
    meta_path = os.path.join(out_dir, "meta.csv")
    done = {} if force else fw.load_progress(prog_path)
    meta = read_meta(meta_path)
    stats = {"ok": 0, "skipped": 0, "missing": 0, "error": 0}
    print(f"{len(titles)} titles, lang={lang}, infobox={'on' if infobox else 'off'}, out={out_dir}")

    with open(prog_path, "a", encoding="utf-8") as prog:
        for i, title in enumerate(titles, 1):
            if done.get((lang, title)) in ("ok", "missing"):
                stats["skipped"] += 1
                continue
            try:
                info, md_text, raw = fetch_article_md(lang, title, infobox=infobox)
                rel_md = f"articles/{lang}_{info['page_id']}.md"
                abs_md = os.path.join(out_dir, rel_md)
                sha = write_text_atomic(md_text, abs_md)
                if keep_raw:
                    raw_path = os.path.join(out_dir, f"articles/{lang}_{info['page_id']}.raw.wikitext.gz")
                    with gzip.open(raw_path, "wt", encoding="utf-8") as gf:
                        gf.write(raw)
                info["md_path"] = rel_md
                info["md_sha256"] = sha
                meta[rel_md] = info
                write_meta(meta_path, meta)
                st, pid, msg = "ok", info["page_id"], f"{os.path.getsize(abs_md) // 1024} KB (rev {info['revision_id']})"
            except fw.PageMissing:
                st, pid, msg = "missing", "", "page does not exist"
            except Exception as e:
                st, pid, msg = "error", "", f"{type(e).__name__}: {e}"[:200]
            stats[st] += 1
            prog.write(f"{st}\t{lang}\t{title}\t{pid}\t{msg}\n")
            prog.flush()
            print(f"[{i}/{len(titles)}] {st:7s} {title}  " + (f"-> {lang}_{pid}.md {msg}" if st == "ok" else msg))
            time.sleep(delay)
    print(f"meta.csv: {len(meta)} articles | {stats}")
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="?", help="Single Wikipedia article URL")
    ap.add_argument("--list", help="page_list.md: fetch every title in it")
    ap.add_argument("--out", default="dataset_md", help="output directory (default: dataset_md)")
    ap.add_argument("--lang", help="override wiki language (default: from list header or 'vi')")
    ap.add_argument("--infobox", action="store_true", help="include infobox table in Markdown")
    ap.add_argument("--keep-raw", action="store_true", help="also save raw wikitext (.raw.wikitext.gz)")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between pages (default: 1)")
    ap.add_argument("--limit", type=int, help="only process first N titles")
    ap.add_argument("--force", action="store_true", help="refetch titles already done")
    a = ap.parse_args()

    if a.list:
        run_pipeline(
            a.list, a.out, lang=a.lang, infobox=a.infobox,
            keep_raw=a.keep_raw, delay=a.delay, limit=a.limit, force=a.force,
        )
    elif a.url:
        lang, title = fw.parse_url(a.url)
        info, md_text, raw = fetch_article_md(lang, title, infobox=a.infobox)
        rel_md = f"articles/{lang}_{info['page_id']}.md"
        abs_md = os.path.join(a.out, rel_md)
        sha = write_text_atomic(md_text, abs_md)
        if a.keep_raw:
            raw_path = os.path.join(a.out, f"articles/{lang}_{info['page_id']}.raw.wikitext.gz")
            with gzip.open(raw_path, "wt", encoding="utf-8") as gf:
                gf.write(raw)
        info["md_path"] = rel_md
        info["md_sha256"] = sha
        meta_path = os.path.join(a.out, "meta.csv")
        meta = read_meta(meta_path)
        meta[rel_md] = info
        write_meta(meta_path, meta)
        print(f"ok {info['title']} -> {abs_md} (rev {info['revision_id']}, {len(md_text)} chars)")
    else:
        ap.error("provide either a Wikipedia URL or --list page_list.md")


if __name__ == "__main__":
    main()
