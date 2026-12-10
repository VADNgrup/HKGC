"""Wikipedia -> structured JSON (sections with [ref:N] markers, refs[], links, tables, media) + meta.csv.

JSON holds page_id + content (sections, refs, [infoboxes]); every other metadata field (title, revision, categories,
counts) lives in meta.csv, one row per article, linked by json_path / page_id (+ lang, also in the file name).

Single article:  fetch_wiki.py "https://vi.wikipedia.org/wiki/Hồ_Chí_Minh" out.json [--infobox] [--keep-raw]   (+ out.meta.csv)
Full pipeline:   fetch_wiki.py --list page_list.md [--out dataset] [--infobox] [--keep-raw] [--delay 1] [--limit N]
                 -> dataset/articles/<lang>_<page_id>.json, dataset/meta.csv, dataset/progress.tsv (resumable)
Migrate old data: fetch_wiki.py --migrate --out dataset   (older JSON layouts -> current, no refetch)
Refresh counts:   fetch_wiki.py --meta-only --out dataset   (recompute stats/sha from the JSON files; identity columns are kept)
Schema notes: see SCHEMA.md
"""
import argparse
import csv
import glob
import gzip
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from urllib.parse import unquote, urlparse

import mwparserfromhell as mw
import requests
from mwparserfromhell.nodes import Template, Text

UA = "wiki-dataset-research/0.1 (academic research prototype)"
SEP = "\x01"  # internal list/line separator
SKIP_SECTIONS = {
    "references", "external links", "see also", "notes", "further reading", "bibliography",
    "footnotes", "sources", "citations",
    "tham khảo", "liên kết ngoài", "xem thêm", "chú thích", "ghi chú", "thư mục", "đọc thêm",
}
CITE_RE = re.compile(r"^(cite|chú thích|citation|trích dẫn)", re.I)
SHORT_RE = re.compile(r"^(harv|sfn|sfnp|sfnm|harvp|harvtxt|harvnb|harvard citation|citeref|efn-)", re.I)
INFOBOX_RE = re.compile(r"^(infobox|thông tin|thông_tin|taxobox|speciesbox)", re.I)
INFOBOX_SKIP_KEYS = {"image", "imagesize", "image_size", "signature", "signature_alt", "alt",
                     "image_upright", "signature_size", "imagealt", "image_skyline", "image_map",
                     "map", "map_caption", "image_flag", "image_seal", "image_shield", "logo", "logo_size"}
FILE_NS = re.compile(r"^(file|image|tập tin|têp tin|hình|hình ảnh|ảnh)\s*:", re.I)
CAT_NS = re.compile(r"^(category|thể loại)\s*:", re.I)
NS_SKIP = re.compile(r"^(wikipedia|wp|mẫu|template|help|special|talk|user|portal|wikt|commons|d|wikidata)\s*:", re.I)
MEDIA_OPTS = re.compile(r"^(thumb|thumbnail|nhỏ|frame|frameless|border|left|right|center|none|trái|phải|giữa|"
                        r"upright.*|\d+(x\d+)?px|x\d+px|thế\s*=.*|alt\s*=.*|link\s*=.*|lang\s*=.*|page\s*=.*|"
                        r"class\s*=.*|baseline|middle|sub|super|top|text-top|bottom|text-bottom)$", re.I)
MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December")
DATE_RE = re.compile(
    rf"^(\d{{1,4}}( ?(BC|AD|BCE|CE))?|\d{{4}}s|({MONTHS}) \d{{1,2}}|\d{{1,2}} ({MONTHS})|({MONTHS}) \d{{4}}|"
    r"\d{1,2} tháng \d{1,2}|tháng \d{1,2}|(thập niên|thế kỷ|century|decade) .*|\d{1,2}(st|nd|rd|th) century)$", re.I)


# ----------------------------------------------------------------------------- API
def parse_url(url):
    p = urlparse(url)
    return p.netloc.split(".")[0], unquote(p.path.split("/wiki/", 1)[1]).replace("_", " ")


def api(lang, **params):
    params.update(format="json", formatversion=2)
    for attempt in range(6):
        r = requests.get(f"https://{lang}.wikipedia.org/w/api.php", params=params,
                         headers={"User-Agent": UA}, timeout=60)
        if r.status_code in (429, 503):
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()


class PageMissing(Exception):
    pass


def fetch_page(lang, title):
    d = api(lang, action="query", titles=title, redirects=1,
            prop="revisions|pageprops|pageterms|categories", rvprop="ids|timestamp|user|comment|content",
            rvslots="main", wbptterms="description", cllimit="max", clshow="!hidden")
    page = d["query"]["pages"][0]
    if page.get("missing") or page.get("invalid") or not page.get("revisions"):
        raise PageMissing(title)
    return page, page["revisions"][0]


# ----------------------------------------------------------------------------- template flattening
def tpl_name(t):
    return re.sub(r"\s+", " ", str(t.name).strip().lower())


def positional(t):
    return [str(p.value).strip() for p in t.params if not p.showkey and str(p.value).strip()]


def named(t, *keys):
    for p in t.params:
        if p.showkey and str(p.name).strip().lower() in keys:
            v = str(p.value).strip()
            if v:
                return v
    return None


LIST_TPL = {"plainlist", "unbulleted list", "ubl", "flatlist", "hlist", "bulleted list", "collapsible list",
            "plain list", "danh sách", "nowraplinks"}
DATE_TPL = re.compile(r"^(birth date|death date|start date|end date|birth-date|death-date|ngày sinh|ngày mất|"
                      r"birth date and age|death date and age|ngày bắt đầu|ngày kết thúc|start date and age|"
                      r"bda|dda|ngày sinh và tuổi|ngày mất và tuổi|date)\b")


def flatten_template(t):
    """Return wikitext replacement for useful presentational templates; None = leave to strip_code."""
    n = tpl_name(t)
    pos = positional(t)
    if n in LIST_TPL:
        items = [re.sub(r"^\s*[*#:]+\s*", "", x) for p in pos for x in p.split("\n") if x.strip()]
        return SEP.join(i for i in items if i)
    if DATE_TPL.match(n):
        nums = [p for p in pos if re.fullmatch(r"\d{1,4}", p)]
        if len(nums) >= 3:
            y, m, d = nums[0], nums[1], nums[2]
            return f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
        if len(nums) == 2:
            return f"{int(nums[0]):04d}-{int(nums[1]):02d}"
        return pos[0] if pos else None
    if n in ("convert", "chuyển đổi", "cvt"):
        return " ".join(pos[:2]) if pos else None
    if n in ("val", "gtn"):
        return " ".join(pos[:2]) if pos else None
    if n in ("nowrap", "nobr", "small", "big", "smaller", "larger", "nobold", "noitalic", "abbr", "tooltip",
             "lang", "lang-en", "linktext", "no break", "mvar", "math", "chem", "sup", "sub", "em", "strong",
             "color", "font color", "text", "thinsp", "nbsp") or n.startswith("lang-") or n.startswith("lang "):
        return pos[-1] if pos else ""
    if n in ("ill", "interlanguage link", "liên kết ngôn ngữ", "link-interwiki", "ill-wd", "interlanguage link multi"):
        return pos[0] if pos else None
    if n in ("snd", "spaced ndash", "ndash", "–"):
        return " – "
    if n in ("mdash", "—"):
        return " — "
    if n in ("circa", "c."):
        return "c. " + " ".join(pos)
    if n in ("frac",):
        return "/".join(pos[:2]) if len(pos) >= 2 else (pos[0] if pos else None)
    if n in ("quote", "blockquote", "cquote", "quotation", "quote box", "trích dẫn"):
        txt = named(t, "text", "quote") or (pos[0] if pos else None)
        return (txt or "") + SEP
    if n in ("efn", "refn", "note", "sfn", "sfnp", "sfnm", "harvnb", "harv", "harvp", "harvtxt", "clear", "-", "reflist",
             "references", "refbegin", "refend", "main", "see also", "further", "xem thêm", "chính", "tóm tắt",
             "portal", "commons", "wikiquote", "wikisource", "toc", "notelist", "cn", "citation needed", "fact",
             "clarify", "when", "who", "dubious", "failed verification", "better source needed"):
        return ""
    return None


def flatten_templates(code):
    for t in reversed(code.filter_templates(recursive=True)):
        if INFOBOX_RE.match(str(t.name).strip()):
            continue
        rep = flatten_template(t)
        if rep is None:
            continue
        try:
            code.replace(t, rep)
        except ValueError:
            pass


# ----------------------------------------------------------------------------- refs
def get_params(tpl):
    out = {}
    for p in tpl.params:
        k = re.sub(r"\s+", " ", str(p.name).strip().lower())
        v = mw.parse(str(p.value)).strip_code().strip()
        if v and p.showkey:
            out[k] = v
    return out


def pick(p, *keys):
    return next((p[k] for k in keys if p.get(k)), None)


def cite_authors(p):
    a = pick(p, "vauthors", "authors", "author", "tác giả", "tác_giả")
    if a:
        return a
    last, first = pick(p, "last", "họ"), pick(p, "first", "tên")
    if last:
        return " ".join(f"{last} {first or ''}".split())
    names = []
    for i in range(1, 11):
        ln, fn = p.get(f"last{i}") or p.get(f"author{i}"), p.get(f"first{i}")
        if ln:
            names.append(f"{ln} {fn}".strip() if fn else ln)
    return "; ".join(names) or None


def short_cite(t):
    pos = [mw.parse(x).strip_code().strip() for x in positional(t)]
    year_i = next((i for i, x in enumerate(pos) if re.fullmatch(r"\d{4}[a-z]?", x)), None)
    authors = ", ".join(pos[:year_i]) if year_i else (pos[0] if pos else "")
    out = {"authors": authors or None, "year": pos[year_i] if year_i is not None else None,
           "page": named(t, "p", "pp", "page", "pages", "loc", "trang")}
    return {k: v for k, v in out.items() if v}


def cite_fields(t):
    """One cite/short template -> flat dict (without id/mentions)."""
    if SHORT_RE.match(str(t.name).strip()):
        return {"type": "short_cite", "short": short_cite(t)}
    p = get_params(t)
    rec = {
        "type": tpl_name(t),
        "title": pick(p, "title", "tựa đề", "tên bài", "tiêu đề", "tên sách", "tên", "chapter", "script-title"),
        "authors": cite_authors(p),
        "journal_or_site": pick(p, "journal", "newspaper", "magazine", "website", "work", "periodical",
                                "tạp chí", "tên báo", "nhà xuất bản", "nhà_xuất_bản", "publisher", "trang web",
                                "công trình"),
        "date": pick(p, "date", "year", "ngày", "năm", "ngày tháng", "ngày_tháng"),
        "url": pick(p, "url", "chapter-url", "địa chỉ", "liên kết"),
        "doi": p.get("doi"), "pmid": p.get("pmid"), "pmc": p.get("pmc"), "arxiv": p.get("arxiv"),
        "isbn": p.get("isbn"), "issn": p.get("issn"),
        "accessed": pick(p, "access-date", "accessdate", "ngày truy cập", "ngày_truy_cập"),
    }
    return {k: v for k, v in rec.items() if v not in (None, "")}


def ref_record(rid, tag):
    attrs = {str(a.name).strip(): str(a.value).strip().strip('"') for a in tag.attributes}
    rec = {"id": rid, "name": attrs.get("name"), "group": attrs.get("group"), "type": "free_text", "mentions": []}
    if not has_body(tag):
        return {k: v for k, v in rec.items() if v not in (None, "")}
    body = tag.contents
    cites = [t for t in body.filter_templates(recursive=True)
             if CITE_RE.match(str(t.name).strip()) or SHORT_RE.match(str(t.name).strip())]
    # drop cites nested inside another cite (e.g. a short cite wrapped in cite template)
    parts = [cite_fields(t) for t in cites if t is not None]
    parts = [x for x in parts if len(x) > 1 or x.get("short")]
    if len(parts) == 1:
        rec.update(parts[0])
    elif len(parts) > 1:
        rec["type"] = "multi"
        rec["parts"] = parts
    else:
        txt = re.sub(r"\s+", " ", mw.parse(str(body)).strip_code()).strip()
        rec["text"] = txt
        m = re.search(r"https?://[^\s|}\]<]+", str(body))
        if m:
            rec["url"] = m.group(0)
    return {k: v for k, v in rec.items() if v not in (None, "")} | {"mentions": []}


def ref_key(r):
    """Stable cross-revision key: identifier if any, else hash of normalised title+url / short / text."""
    for k in ("doi", "pmid", "pmc", "arxiv", "isbn"):
        if r.get(k):
            return f"{k}:{str(r[k]).lower()}"
    if r.get("parts"):
        basis = "".join(ref_key(x) for x in r["parts"])
        pre = "m:"
    elif r.get("short"):
        basis = "".join(r["short"].get(k, "") for k in ("authors", "year", "page"))
        pre = "s:"
    else:
        basis = (r.get("title") or "") + (r.get("url") or "") or r.get("text") or ""
        pre = "h:"
    return pre + hashlib.sha1(re.sub(r"\W+", "", basis.lower()).encode()).hexdigest()[:10]


def is_ref(t):
    return str(t.tag).strip().lower() == "ref"


def has_body(tag):
    return (not tag.self_closing) and tag.contents is not None and bool(str(tag.contents).strip())


# ----------------------------------------------------------------------------- links / text
HEAD_RE = re.compile(r"^(={1,6})\s*(.+?)\s*\1\s*$", re.M)


def split_sections(raw):
    out, last, title, level = [], 0, "(Top)", 0
    for m in HEAD_RE.finditer(raw):
        out.append((title, level, raw[last:m.start()]))
        title, level, last = mw.parse(m.group(2)).strip_code().strip(), len(m.group(1)), m.end()
    out.append((title, level, raw[last:]))
    return out


def clean_label(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s)).strip()


def get_links(node):
    """Deduped wikilinks: [{target, n, labels?, date?}]. Skips file/category/meta namespaces."""
    agg = {}
    for wl in node.filter_wikilinks():
        tgt = re.sub(r"\s+", " ", str(wl.title).strip()).split("#")[0].strip()
        if not tgt or FILE_NS.match(tgt) or CAT_NS.match(tgt) or NS_SKIP.match(tgt):
            continue
        lab = clean_label(str(wl.text)) if wl.text is not None else tgt
        e = agg.setdefault(tgt, {"target": tgt, "n": 0, "labels": []})
        e["n"] += 1
        if lab and lab != tgt and lab not in e["labels"]:
            e["labels"].append(lab)
    out = []
    for e in agg.values():
        if not e["labels"]:
            del e["labels"]
        if DATE_RE.match(e["target"]):
            e["date"] = True
        out.append(e)
    return out


def clean_text(code):
    txt = code.strip_code(normalize=True, collapse=True)
    txt = re.sub(r"<ref[^<>]*</ref>|</?ref[^>]*>", "", txt)                 # malformed leftovers
    txt = re.sub(r"</?(br|blockquote|small|big|center|div|span|sup|sub|u|s|del|ins|cite|code|nowiki|poem|"
                 r"references|gallery|noinclude|onlyinclude|includeonly)[^>]*>", " ", txt)
    txt = re.sub(r"'{2,}", "", txt)                                          # bold/italic quotes
    txt = re.sub(r"\(\s*[;,:\s]*\)|\[\s*[;,:\s]*\]", "", txt)                 # empty () left by dropped templates
    txt = re.sub(r"\(\s*[;,]\s*", "(", txt)
    txt = re.sub(r"[ \t]+([,.;:])", r"\1", txt)
    txt = txt.replace(SEP, "\n").replace("\xa0", " ")
    lines = []
    for l in txt.split("\n"):
        l = re.sub(r"[ \t]+", " ", l).strip()
        if not l or re.fullmatch(r"[*#:;|!\-+ ]+", l) or re.match(r"^(__\w+__)$", l):
            continue
        lines.append(l)
    return "\n".join(lines).strip()


def render(txt, idx, refs):
    """Replace @@REFn@@ by [ref:n]; record section-relative mention offsets."""
    buf, ids = "", []
    for piece in re.split(r"(@@REF\d+@@)", txt):
        m = re.fullmatch(r"@@REF(\d+)@@", piece)
        if m:
            rid = int(m.group(1))
            refs[rid - 1]["mentions"].append([idx, len(buf)])
            if rid not in ids:
                ids.append(rid)
            buf += f"[ref:{rid}]"
        else:
            buf += piece
    return buf, ids


def mark_refs(s):
    return re.sub(r"@@REF(\d+)@@", r"[ref:\1]", s)


def mark_and_register(s, idx, refs, ids):
    """Refs inside tables/captions: keep [ref:n] marker, mention offset -1 = 'in section tables/media'."""
    for m in re.finditer(r"@@REF(\d+)@@", s):
        rid = int(m.group(1))
        refs[rid - 1]["mentions"].append([idx, -1])
        if rid not in ids:
            ids.append(rid)
    return mark_refs(s)


# ----------------------------------------------------------------------------- media / tables
def extract_media(code):
    media = []
    for wl in list(code.filter_wikilinks()):
        tgt = str(wl.title).strip()
        if FILE_NS.match(tgt):
            cap = None
            if wl.text is not None:
                parts = [x.strip() for x in str(wl.text).split("|")]
                caps = [x for x in parts if x and not MEDIA_OPTS.match(x)]
                if caps:
                    cap = clean_label(mw.parse(caps[-1]).strip_code())
            media.append({"file": tgt.split(":", 1)[1].strip(), **({"caption": cap} if cap else {})})
            _safe_remove(code, wl)
        elif CAT_NS.match(tgt):
            _safe_remove(code, wl)
    for g in list(code.filter_tags(matches=lambda t: str(t.tag).strip().lower() == "gallery")):
        for line in str(g.contents or "").split("\n"):
            m = re.match(r"^\s*([^|]+?)\s*(?:\|(.*))?$", line)
            if m and FILE_NS.match(m.group(1) if ":" in m.group(1) else "File:" + m.group(1)):
                media.append({"file": m.group(1).split(":", 1)[-1].strip(),
                              **({"caption": clean_label(mw.parse(m.group(2)).strip_code())} if m.group(2) else {})})
        _safe_remove(code, g)
    return media


def _safe_remove(code, node):
    try:
        code.remove(node)
    except ValueError:
        pass


def extract_tables(code):
    tables = []
    for tb in list(code.filter_tags(matches=lambda t: str(t.tag).strip().lower() == "table", recursive=True)):
        try:
            cap_tag = next(iter(tb.contents.filter_tags(matches=lambda t: str(t.tag).strip().lower() == "caption",
                                                       recursive=False)), None)
            rows = []
            for tr in tb.contents.filter_tags(matches=lambda t: str(t.tag).strip().lower() == "tr", recursive=False):
                cells = []
                for c in tr.contents.filter_tags(matches=lambda t: str(t.tag).strip().lower() in ("td", "th"),
                                                 recursive=False):
                    ccode = mw.parse(str(c.contents))
                    flatten_templates(ccode)
                    cells.append(clean_label(clean_text(ccode).replace("\n", " ")))
                if any(cells):
                    rows.append(cells)
            if rows:
                t = {"rows": rows[:300]}
                if cap_tag is not None:
                    cp = clean_label(clean_text(mw.parse(str(cap_tag.contents))))
                    if cp:
                        t["caption"] = cp
                tables.append(t)
        except Exception:
            pass
        _safe_remove(code, tb)
    return tables


# ----------------------------------------------------------------------------- infobox
def dedupe_links(links):
    return links


def field_value(val_code):
    for t in list(val_code.filter_templates()):                # nested infobox -> its own record
        if INFOBOX_RE.match(str(t.name).strip()):
            _safe_remove(val_code, t)
    for wl in list(val_code.filter_wikilinks()):
        if FILE_NS.match(str(wl.title).strip()):
            _safe_remove(val_code, wl)
    flatten_templates(val_code)
    links = get_links(val_code)
    for br in list(val_code.filter_tags(matches=lambda t: str(t.tag).strip().lower() == "br")):
        val_code.replace(br, SEP)
    txt = val_code.strip_code(normalize=True, collapse=True)
    txt = re.sub(r"<[^>]+>", " ", txt).replace("\n", SEP)
    values = [re.sub(r"\s+", " ", v).strip(" ,;*") for v in txt.split(SEP)]
    values = [mark_refs(v) for v in values if v and not re.fullmatch(r"[*#:;|!\- ]+", v)]
    if not values:
        return None
    out = {"text": "; ".join(values)}
    if len(values) > 1:
        out["values"] = values
    if links:
        out["links"] = links
    return out


def infobox_type(name):
    n = re.sub(r"[_\s]+", " ", name.strip().lower())
    t = re.sub(r"^(infobox|thông tin|taxobox|speciesbox)\s*", "", n).strip()
    return t or n


def parse_infobox(tpl, ib_id):
    """One infobox template -> record (no section; lives in article-level infoboxes[])."""
    name = re.sub(r"\s+", " ", str(tpl.name).strip())
    fields = {}
    for p in tpl.params:
        key = str(p.name).strip()
        if key.lower() in INFOBOX_SKIP_KEYS:
            continue
        fv = field_value(mw.parse(str(p.value)))
        if fv:
            fields[key] = fv
    split = {}
    for k in fields:
        m = re.fullmatch(r"(\d*)(.*?)(\d*)", k)
        split[k] = (m.group(1) or m.group(3) or "", m.group(2) or k)
    numbered_bases = {b for (g, b) in split.values() if g}
    general, groups = {}, {}
    for k, v in fields.items():
        gid, base = split[k]
        if gid:
            groups.setdefault(gid, {})[base] = v
        elif base in numbered_bases:
            groups.setdefault("1", {})[base] = v
        else:
            general[k] = v
    groups = [{"group": g, **fs} for g, fs in sorted(groups.items(), key=lambda x: int(x[0]))]
    blob = json.dumps(fields, ensure_ascii=False)
    ref_ids = sorted({int(i) for i in re.findall(r"\[ref:(\d+)\]", blob)})
    links = {}
    for v in fields.values():
        for l in v.get("links", []):
            e = links.setdefault(l["target"], {"target": l["target"], "n": 0})
            e["n"] += l.get("n", 1)
            if l.get("date"):
                e["date"] = True
            for lab in l.get("labels", []):
                e.setdefault("labels", [])
                if lab not in e["labels"]:
                    e["labels"].append(lab)
    return {"id": ib_id, "template": name, "type": infobox_type(name), "parent": None,
            "section_idx": None, "section_title": None, "ref_ids": ref_ids,
            "fields": general, "groups": groups, "links": list(links.values())}


# ----------------------------------------------------------------------------- build
def standalone(code, tpl):
    nodes = code.nodes
    try:
        i = next(k for k, n in enumerate(nodes) if n is tpl)
    except StopIteration:
        return False
    prev_ok = i == 0 or (isinstance(nodes[i - 1], Text) and nodes[i - 1].value.endswith("\n")) \
        or (isinstance(nodes[i - 1], Template))
    next_ok = i == len(nodes) - 1 or (isinstance(nodes[i + 1], Text) and nodes[i + 1].value.startswith("\n")) \
        or (isinstance(nodes[i + 1], Template))
    return prev_ok and next_ok


def build(wikitext, infobox=False):
    """Return (sections, refs, infoboxes). infoboxes is [] unless infobox=True."""
    # ref bodies defined anywhere (e.g. <references>/{{reflist|refs=}} in skipped sections)
    defs = {}
    for tag in mw.parse(wikitext).filter_tags(matches=is_ref):
        nm = next((str(a.value).strip().strip('"') for a in tag.attributes if str(a.name).strip() == "name"), None)
        if nm and has_body(tag) and nm not in defs:
            defs[nm] = tag

    refs, by_key, sections, infoboxes = [], {}, [], []
    for title, level, body in split_sections(wikitext):
        if title.lower() in SKIP_SECTIONS:
            continue
        code = mw.parse(body)
        if not infobox:                      # default: drop infoboxes before refs are registered
            for t in [t for t in code.filter_templates(recursive=True) if INFOBOX_RE.match(str(t.name).strip())]:
                _safe_remove(code, t)
        n_refs_before = len(refs)
        for tag in list(code.filter_tags(matches=is_ref)):
            try:
                code.index(tag, recursive=True)
            except ValueError:               # ref nested inside a ref already replaced: part of the outer ref
                continue
            name = next((str(a.value).strip().strip('"') for a in tag.attributes
                         if str(a.name).strip() == "name"), None)
            if name in by_key:
                rid = by_key[name]
            else:
                src = tag if (has_body(tag) or name not in defs) else defs[name]
                rid = len(refs) + 1
                rec = ref_record(rid, src)
                if src is not tag:  # keep attributes (group) of the citing tag
                    rec.setdefault("name", name)
                refs.append(rec)
                if name:
                    by_key[name] = rid
            code.replace(tag, f"@@REF{rid}@@")

        infos = [t for t in code.filter_templates(recursive=True) if INFOBOX_RE.match(str(t.name).strip())]
        pending = []
        for t in infos:                                        # 1) gather everything first
            rec = parse_infobox(t, len(infoboxes))
            anc = [a for a in code.get_ancestors(t) if any(a is x for x in infos)]
            if anc:                                            # nearest enclosing infobox = shortest ancestor
                near = min(anc, key=lambda a: len(str(a)))
                rec["parent"] = next(r["id"] for r, x in zip(pending, infos) if x is near)
            infoboxes.append(rec)
            pending.append(rec)
        for t, rec in zip(infos, pending):                     # 2) then remove (top-level ones)
            if rec["parent"] is None:
                _safe_remove(code, t)
        if level == 0:
            for tpl in list(code.filter_templates(recursive=False)):
                if standalone(code, tpl):                      # hatnotes / maintenance banners
                    _safe_remove(code, tpl)
        flatten_templates(code)
        tables = extract_tables(code)
        media = extract_media(code)
        links = get_links(code)
        txt = clean_text(code)
        keep = bool(txt or tables)
        sec_idx = len(sections) if keep else None
        for ib in pending:
            ib["section_idx"], ib["section_title"] = sec_idx, title
            for rid in ib["ref_ids"]:
                refs[rid - 1]["mentions"].append([sec_idx if sec_idx is not None else 0, -1])
        if not keep:
            continue
        idx = len(sections)
        buf, ids = render(txt, idx, refs)
        for t in tables:
            t["rows"] = [[mark_and_register(c, idx, refs, ids) for c in row] for row in t["rows"]]
            if "caption" in t:
                t["caption"] = mark_and_register(t["caption"], idx, refs, ids)
        for m in media:
            if "caption" in m:
                m["caption"] = mark_and_register(m["caption"], idx, refs, ids)
        for rid in range(n_refs_before + 1, len(refs) + 1):    # refs only used inside dropped templates
            if not refs[rid - 1]["mentions"]:
                refs[rid - 1]["mentions"].append([idx, -1])
                ids.append(rid)
        sec = {"idx": idx, "title": title, "level": level, "kind": "text", "text": buf,
               "ref_ids": ids, "links": links}
        if media:
            sec["media"] = media
        if tables:
            sec["tables"] = tables
        sections.append(sec)

    stack = []
    for sec in sections:
        if sec["kind"] == "infobox" or sec["level"] == 0:
            sec["path"] = [sec["title"]]
            continue
        while stack and stack[-1][0] >= sec["level"]:
            stack.pop()
        sec["path"] = [t for _, t in stack] + [sec["title"]]
        stack.append((sec["level"], sec["title"]))
    for r in refs:
        r["key"] = ref_key(r)
        if "text" in r:
            r["text"] = r["text"][:300]
    return sections, refs, infoboxes




# ----------------------------------------------------------------------------- article
def build_article(lang, title, infobox=False):
    """-> (info, body, raw). info = metadata (goes to meta.csv); body = content (goes to the JSON file)."""
    page, rev = fetch_page(lang, title)
    raw = rev["slots"]["main"]["content"]
    sections, refs, infoboxes = build(raw, infobox=infobox)
    info = {
        "page_id": page["pageid"], "title": page["title"], "lang": lang,
        "wikidata_id": page.get("pageprops", {}).get("wikibase_item"),
        "description": (page.get("terms", {}) or {}).get("description", [None])[0],
        "revision_id": rev["revid"], "revision_timestamp": rev["timestamp"],
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "categories": [CAT_NS.sub("", c["title"]).strip() for c in page.get("categories", [])],
    }
    body = {"page_id": info["page_id"]}            # the only metadata kept in the JSON: join key to meta.csv
    if infobox:
        body["infoboxes"] = infoboxes
    body["sections"], body["refs"] = sections, refs
    return info, body, raw


def build_article_url(url, infobox=False):
    lang, title = parse_url(url)
    return build_article(lang, title, infobox=infobox)


def json_bytes(body):
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def write_json(body, raw, out_path, keep_raw=False):
    """Atomic write; returns sha256 of the written bytes."""
    if keep_raw:
        raw_path = out_path.rsplit(".", 1)[0] + ".raw.wikitext.gz"
        with gzip.open(raw_path, "wt", encoding="utf-8") as f:
            f.write(raw)
        body["raw_path"] = os.path.basename(raw_path)
        body["raw_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
    data = json_bytes(body)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(out_path + ".tmp", out_path)
    return hashlib.sha256(data).hexdigest()


# ----------------------------------------------------------------------------- meta.csv
ACAD_RE = re.compile(r"journal|conference|thesis|proceedings|arxiv|biorxiv|medrxiv|tạp chí|luận|hội nghị", re.I)
NEWS_RE = re.compile(r"news|press|magazine|báo", re.I)
BOOK_RE = re.compile(r"book|encyclopedia|sách|bách khoa", re.I)
WEB_RE = re.compile(r"web|trang", re.I)
RANK = ("academic", "news", "book", "web", "other")
CAT_SEP = ";"          # categories are joined with ";" in one meta.csv cell (names containing ";" are not expected)


def ref_class(r):
    """academic > news > book > web > other (best class among a multi-ref's parts)."""
    best = 4
    for p in r.get("parts") or [r]:
        t = p.get("type", "")
        if any(p.get(k) for k in ("doi", "pmid", "pmc", "arxiv")) or ACAD_RE.search(t):
            c = 0
        elif NEWS_RE.search(t):
            c = 1
        elif p.get("isbn") or BOOK_RE.search(t):
            c = 2
        elif WEB_RE.search(t) or (t == "free_text" and p.get("url")):
            c = 3
        else:
            c = 4
        best = min(best, c)
    return RANK[best]


META_COLS = [
    "page_id", "lang", "title", "url", "wikidata_id", "description",
    "revision_id", "revision_timestamp", "fetched_at", "categories",
    "text_chars", "n_sections", "n_refs", "n_refs_academic", "n_refs_news", "n_refs_book", "n_refs_web",
    "n_links", "n_infoboxes", "json_path", "json_sha256",
]
# columns that only exist in meta.csv (cannot be recomputed from the JSON) -> kept as-is by --meta-only
IDENTITY_COLS = {"page_id", "lang", "title", "url", "wikidata_id", "description", "revision_id",
                 "revision_timestamp", "fetched_at", "categories"}


def identity_row(info):
    return {
        "page_id": info["page_id"], "lang": info["lang"], "title": info["title"],
        "url": f"https://{info['lang']}.wikipedia.org/wiki/{info['title'].replace(' ', '_')}",
        "wikidata_id": info.get("wikidata_id"), "description": info.get("description"),
        "revision_id": info["revision_id"], "revision_timestamp": info["revision_timestamp"],
        "fetched_at": info["fetched_at"], "categories": CAT_SEP.join(info["categories"]),
    }


def stats_row(body, json_path, sha):
    secs, refs, ib = body["sections"], body["refs"], body.get("infoboxes")
    cls = [ref_class(r) for r in refs]
    row = {
        "text_chars": sum(len(re.sub(r"\[ref:\d+\]", "", s["text"])) for s in secs),
        "n_sections": len(secs), "n_refs": len(refs),
        "n_links": sum(l["n"] for s in secs for l in s["links"]),
        "n_infoboxes": len(ib) if ib is not None else None,     # empty = infobox not extracted (no --infobox)
        "json_path": json_path, "json_sha256": sha,
    }
    for c in RANK[:4]:                                           # n_refs_other = n_refs - the four below
        row[f"n_refs_{c}"] = cls.count(c)
    return row


def read_meta(path):
    """meta.csv -> {json_path: row(dict of str)}; {} if missing."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["json_path"]: r for r in csv.DictReader(f)}


def write_meta(path, rows):
    with open(path + ".tmp", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=META_COLS, quoting=csv.QUOTE_ALL, lineterminator="\n",
                           extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))
    os.replace(path + ".tmp", path)


def refresh_meta(out_dir):
    """Recompute the JSON-derived columns (counts, sha); identity columns come from the existing meta.csv."""
    path = os.path.join(out_dir, "meta.csv")
    rows = read_meta(path)
    for jp in list(rows):
        f = os.path.join(out_dir, jp)
        if not os.path.exists(f):
            print(f"meta: JSON missing, row dropped: {jp}", file=sys.stderr)
            del rows[jp]
            continue
        data = open(f, "rb").read()
        rows[jp].update(stats_row(json.loads(data), jp, hashlib.sha256(data).hexdigest()))
    known = set(rows)
    for f in glob.glob(os.path.join(out_dir, "articles", "*.json")):
        jp = os.path.relpath(f, out_dir).replace(os.sep, "/")
        if jp not in known:
            print(f"meta: no metadata row for {jp} (metadata only lives in meta.csv; refetch to restore)",
                  file=sys.stderr)
    write_meta(path, rows)
    return len(rows)


def migrate(out_dir):
    """Bring already-downloaded JSON to the current layout without refetching. Idempotent, crash-safe (meta first).
    v2 (metadata inside the JSON)  -> metadata moved to meta.csv, JSON keeps page_id + content
    v3 (no page_id in the JSON)    -> page_id added from meta.csv"""
    legacy = ("schema_version", "page_id", "title", "lang", "wikidata_id", "description", "revision_id",
              "revision_timestamp", "revision_user", "revision_comment", "fetched_at", "categories")
    meta_path = os.path.join(out_dir, "meta.csv")
    rows, n, skipped = read_meta(meta_path), 0, 0
    sep_fixed = 0
    for row in rows.values():                                      # categories separator " | " -> ";"
        if " | " in row.get("categories", ""):
            row["categories"] = CAT_SEP.join(row["categories"].split(" | "))
            sep_fixed += 1
    if sep_fixed:
        write_meta(meta_path, rows)
        print(f"migrate: categories separator converted in {sep_fixed} rows")
    for f in sorted(glob.glob(os.path.join(out_dir, "articles", "*.json"))):
        doc = json.load(open(f, encoding="utf-8"))
        jp = os.path.relpath(f, out_dir).replace(os.sep, "/")
        if "revision_id" in doc:                                   # v2
            info = {k: doc.get(k) for k in legacy}
            info["categories"] = doc.get("categories") or []
            body = {"page_id": doc["page_id"], **{k: v for k, v in doc.items() if k not in legacy}}
            sha = hashlib.sha256(json_bytes(body)).hexdigest()
            rows[jp] = {**identity_row(info), **stats_row(body, jp, sha)}
        elif "page_id" not in doc:                                 # v3 without id
            if jp not in rows:
                print(f"migrate: {jp} has no row in meta.csv, cannot recover page_id (refetch it)", file=sys.stderr)
                continue
            body = {"page_id": int(rows[jp]["page_id"]), **doc}
            rows[jp].update(stats_row(body, jp, hashlib.sha256(json_bytes(body)).hexdigest()))
        else:
            skipped += 1
            continue
        write_meta(meta_path, rows)
        write_json(body, None, f)
        n += 1
    return n, skipped


# ----------------------------------------------------------------------------- batch pipeline
def read_titles(path, lang=None):
    """page_list.md: '# <url>' header gives the language, '- Title' lines give titles."""
    titles, seen = [], set()
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            m = re.search(r"https?://([a-z\-]+)\.wikipedia\.org", line)
            lang = lang or (m.group(1) if m else None)
            continue
        t = line[2:].strip() if line[:2] in ("- ", "* ") else line
        if t and t not in seen:
            seen.add(t)
            titles.append(t)
    return lang or "vi", titles


def load_progress(path):
    done = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            st, lang, title, *_ = line.rstrip("\n").split("\t") + [""] * 4
            done[(lang, title)] = st
    return done


def run_pipeline(list_path, out_dir, lang=None, infobox=False, keep_raw=False, delay=1.0, limit=None, force=False):
    lang, titles = read_titles(list_path, lang)
    if limit:
        titles = titles[:limit]
    os.makedirs(out_dir, exist_ok=True)
    prog_path, meta_path = os.path.join(out_dir, "progress.tsv"), os.path.join(out_dir, "meta.csv")
    done = {} if force else load_progress(prog_path)
    meta = read_meta(meta_path)
    stats = {"ok": 0, "skipped": 0, "missing": 0, "error": 0}
    print(f"{len(titles)} titles, lang={lang}, infobox={'on' if infobox else 'off'}, out={out_dir}")
    with open(prog_path, "a", encoding="utf-8") as prog:
        for i, title in enumerate(titles, 1):
            if done.get((lang, title)) in ("ok", "missing"):
                stats["skipped"] += 1
                continue
            try:
                info, body, raw = build_article(lang, title, infobox=infobox)
                jp = f"articles/{lang}_{info['page_id']}.json"
                sha = write_json(body, raw, os.path.join(out_dir, jp), keep_raw=keep_raw)
                meta[jp] = {**identity_row(info), **stats_row(body, jp, sha)}
                write_meta(meta_path, meta)                      # meta first, progress last: a crash just refetches
                st, pid, msg = "ok", info["page_id"], f"{os.path.getsize(os.path.join(out_dir, jp)) // 1024} KB"
            except PageMissing:
                st, pid, msg = "missing", "", "page does not exist"
            except Exception as e:                               # network / parse error: logged, retried next run
                st, pid, msg = "error", "", f"{type(e).__name__}: {e}"[:200]
            stats[st] += 1
            prog.write(f"{st}\t{lang}\t{title}\t{pid}\t{msg}\n")
            prog.flush()
            print(f"[{i}/{len(titles)}] {st:7s} {title}  " + (f"-> {lang}_{pid}.json {msg}" if st == "ok" else msg))
            time.sleep(delay)
    print(f"meta.csv: {len(meta)} articles | {stats}")
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("args", nargs="*", help="URL OUT.json (single-article mode)")
    ap.add_argument("--list", help="page_list.md: fetch every title in it (full pipeline)")
    ap.add_argument("--out", default="dataset", help="output dir for --list / --meta-only (default: dataset)")
    ap.add_argument("--lang", help="override wiki language (default: from the '# https://xx.wikipedia.org' header)")
    ap.add_argument("--infobox", action="store_true", help="also extract infoboxes[]")
    ap.add_argument("--keep-raw", action="store_true", help="also save raw wikitext (.raw.wikitext.gz)")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between pages (default 1)")
    ap.add_argument("--limit", type=int, help="only the first N titles")
    ap.add_argument("--force", action="store_true", help="refetch titles already done")
    ap.add_argument("--migrate", action="store_true",
                    help="bring already-downloaded JSON (v2 or v3) to the current layout without refetching")
    ap.add_argument("--meta-only", action="store_true", help="recompute counts/sha in meta.csv from the JSON files")
    a = ap.parse_args()
    if a.migrate:
        n, skipped = migrate(a.out)
        print(f"migrated {n} JSON files to schema v3 ({skipped} already v3); meta.csv: {len(read_meta(os.path.join(a.out, 'meta.csv')))} rows")
    elif a.meta_only:
        print("meta.csv:", refresh_meta(a.out), "articles")
    elif a.list:
        run_pipeline(a.list, a.out, a.lang, a.infobox, a.keep_raw, a.delay, a.limit, a.force)
    elif len(a.args) == 2:
        info, body, raw = build_article_url(a.args[0], infobox=a.infobox)
        out = a.args[1]
        sha = write_json(body, raw, out, keep_raw=a.keep_raw)
        meta_path = out.rsplit(".", 1)[0] + ".meta.csv"
        jp = os.path.basename(out)
        write_meta(meta_path, {jp: {**identity_row(info), **stats_row(body, jp, sha)}})
        print(out, os.path.getsize(out), "bytes;", meta_path)
    else:
        ap.error("give either URL OUT.json, or --list page_list.md, or --meta-only")


if __name__ == "__main__":
    main()
