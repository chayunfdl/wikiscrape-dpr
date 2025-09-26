# -*- coding: utf-8 -*-
import re
import os
import json
import time
import argparse
import html
from typing import Dict, Optional, Tuple, List

import requests
import pandas as pd
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from tqdm import tqdm

WIKI_BASE = "https://id.wikipedia.org/wiki"
HEADERS = {
    "User-Agent": "DPR-Scraper/1.0 (+research; contact: example@example.com)"
}

# ============= Util: clean dan normalisasi =============

WIKI_LINK_RE = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
REF_RE = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^/]*/>", re.DOTALL | re.IGNORECASE)
TEMPLATE_RE = re.compile(r"\{\{.*?\}\}", re.DOTALL)
HTML_TAG_RE = re.compile(r"<[^>]+>")
MULTISPACE_RE = re.compile(r"\s+")
PIPE_RE = re.compile(r"\s*\|\s*")

def strip_markup(text: str) -> str:
    if not text:
        return ""
    text = html.unescape(text)
    text = REF_RE.sub(" ", text)
    # ambil isi link wiki [[A|B]] -> B, [[A]] -> A
    text = WIKI_LINK_RE.sub(r"\1", text)
    # buang template {{...}} (nantinya untuk tanggal lahir kita tangani khusus)
    text = TEMPLATE_RE.sub(" ", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = text.replace("&nbsp;", " ")
    text = MULTISPACE_RE.sub(" ", text).strip(" ;,\n\t")
    return text

def parse_birth_from_wikitext(wt: str) -> str:
    """
    Coba ekstrak tanggal lahir dari pola umum di idwiki:
    {{Lahir dan umur|YYYY|MM|DD}}, {{Birth date|...}}, 'lahir = ...', 'tanggal_lahir = ...'
    """
    if not wt:
        return ""
    # Pola template 'Lahir dan umur'
    m = re.search(r"\{\{\s*Lahir dan umur\s*\|\s*(\d{3,4})\s*\|\s*(\d{1,2})\s*\|\s*(\d{1,2})", wt, re.IGNORECASE)
    if m:
        y, mo, d = m.groups()
        return f"{int(d):02d}-{int(mo):02d}-{int(y):04d}"
    # 'Birth date' internasional
    m = re.search(r"\{\{\s*Birth date(?: and age)?\s*\|\s*(\d{3,4})\s*\|\s*(\d{1,2})\s*\|\s*(\d{1,2})", wt, re.IGNORECASE)
    if m:
        y, mo, d = m.groups()
        return f"{int(d):02d}-{int(mo):02d}-{int(y):04d}"
    # Parameter baris: lahir / tanggal_lahir
    line = extract_param_line(wt, ["lahir", "tanggal_lahir", "tgl_lahir"])
    if line:
        # bersihkan markup lalu ambil tanggal-like
        s = strip_markup(line)
        # cari tanggal pola DD Month YYYY / DD-MM-YYYY / YYYY-MM-DD
        date_m = re.search(r"(\d{1,2}\s+[A-Za-zÀ-ÿ]+\.?\s+\d{4}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})", s)
        if date_m:
            return date_m.group(1)
        return s
    return ""

def normalize_text(s: str) -> str:
    s = strip_markup(s)
    # pecah daftar dipisah <br>, ;, •, /, , dan pipe
    s = s.replace("<br>", " ").replace("<br/>", " ").replace("<br />", " ")
    parts = re.split(r"[•;/\n]|<br\s*/?>|,|\|", s)
    parts = [p.strip(" -•;/,|") for p in parts if p and p.strip(" -•;/,|")]
    # gabung ulang dipisahkan koma
    return ", ".join(dict.fromkeys(parts))  # unique order

def extract_param_line(wt: str, keys: List[str]) -> Optional[str]:
    """
    Ambil nilai setelah 'key = value' pada wikitext infobox (baris-awal).
    """
    if not wt:
        return None
    for k in keys:
        # gunakan re MULTILINE untuk awal baris param infobox
        m = re.search(rf"^\s*\|\s*{re.escape(k)}\s*=\s*(.+)$", wt, re.IGNORECASE | re.MULTILINE)
        if m:
            return m.group(1).strip()
    return None

def first_nonempty(*vals) -> str:
    for v in vals:
        if v:
            v = v.strip()
            if v:
                return v
    return ""

# ============= HTTP helpers =============

class NotFound(Exception):
    pass

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=6),
       retry=retry_if_exception_type((requests.RequestException,)))
def get(url: str) -> requests.Response:
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    return r

def wiki_title_from_search(name: str) -> Optional[str]:
    """
    Pakai OpenSearch API Wikipedia untuk dapatkan judul halaman terbaik (id.wikipedia).
    """
    try:
        api = "https://id.wikipedia.org/w/api.php"
        params = {"action": "opensearch", "search": name, "limit": 5, "namespace": 0, "format": "json"}
        r = requests.get(api, params=params, headers=HEADERS, timeout=20)
        r.raise_for_status()
        data = r.json()
        titles = data[1] if isinstance(data, list) and len(data) >= 2 else []
        if titles:
            # heuristik: prefer yang mengandung 'politik' atau 'anggota dpr' pada deskripsi
            descs = data[2] if len(data) >= 3 else []
            scored = []
            for i, t in enumerate(titles):
                d = (descs[i] or "").lower() if i < len(descs) else ""
                score = 0
                if "polit" in d: score += 2
                if "dpr" in d: score += 2
                if "anggota" in d: score += 1
                if "(politikus" in t.lower() or "(politisi" in t.lower(): score += 1
                scored.append((score, t))
            scored.sort(reverse=True)
            return scored[0][1]
        return None
    except Exception:
        return None

def fetch_wikitext(title: str) -> Tuple[str, str]:
    """
    Ambil teks wikitext via ?action=edit. Mengembalikan (wikitext, rendered_html)
    """
    # 1) wikitext
    edit_url = f"{WIKI_BASE}/{title}?action=edit&veswitched=1"
    r = get(edit_url)
    soup = BeautifulSoup(r.text, "html.parser")
    textarea = soup.find("textarea", {"id": "wpTextbox1"}) or soup.find("textarea", {"id": "mw-edittextarea"})
    wikitext = textarea.text if textarea else ""

    # 2) HTML render sebagai fallback parsing infobox
    render_url = f"{WIKI_BASE}/{title}"
    r2 = get(render_url)
    html_render = r2.text
    return wikitext, html_render

def try_titles_for(name: str) -> Optional[str]:
    """
    Kembalikan judul halaman yang mungkin paling tepat untuk nama.
    Coba: nama apa adanya, nama (politikus), hasil search API.
    """
    candidates = [name.strip()]
    # Tambah kandidat "(politikus)" & "(politisi)"
    if "(" not in name:
        candidates += [f"{name} (politikus)", f"{name} (politisi)"]
    # terjemah spasi -> underscore
    for t in candidates:
        url = f"{WIKI_BASE}/{t.replace(' ', '_')}"
        try:
            r = get(url)
            if r.status_code == 200:
                return t.replace(" ", "_")
        except Exception:
            pass
    # fallback: search API
    t = wiki_title_from_search(name)
    if t:
        return t.replace(" ", "_")
    return None

# ============= Parser inti =============

def parse_infobox_fields(wikitext: str, html_render: str) -> Dict[str, str]:
    """
    Ekstrak semua kolom yang diminta dari gabungan wikitext + fallback HTML.
    """
    out = {
        "nama": "",
        "tanggal_lahir": "",
        "orang_tua": "",
        "suami_istri": "",
        "anak": "",
        "kerabat_keluarga_besar": "",
        "partai": "",
        "tahun_jabatan": "",
        "jabatan": "",
        "daerah_jabatan": ""
    }

    # --- dari wikitext (paling kaya untuk relasi keluarga) ---
    wt = wikitext or ""
    # Nama
    nm = extract_param_line(wt, ["nama", "name", "nama_lengkap"])
    out["nama"] = strip_markup(nm) if nm else ""

    # Lahir / tanggal
    out["tanggal_lahir"] = parse_birth_from_wikitext(wt)

    # Orang tua (bisa 'orangtua', 'ayah', 'ibu', 'parent')
    orangtua = []
    for key in ["orangtua", "orang_tua", "ortu", "parent", "ayah", "ibu"]:
        v = extract_param_line(wt, [key])
        if v:
            orangtua.append(normalize_text(v))
    out["orang_tua"] = ", ".join([p for p in orangtua if p])

    # Pasangan / suami/istri
    pasangan = extract_param_line(wt, ["pasangan", "suami", "istri", "pasangan_hidup"])
    out["suami_istri"] = normalize_text(pasangan) if pasangan else ""

    # Anak
    anak = extract_param_line(wt, ["anak", "putra", "putri"])
    out["anak"] = normalize_text(anak) if anak else ""

    # Kerabat / keluarga besar
    kerabat = extract_param_line(wt, ["kerabat", "keluarga_besar", "relatives"])
    out["kerabat_keluarga_besar"] = normalize_text(kerabat) if kerabat else ""

    # Partai
    partai = extract_param_line(wt, ["partai", "partai_politik", "parpol"])
    out["partai"] = normalize_text(partai) if partai else ""

    # Jabatan (bisa ada jabatan1,2,...)
    jab_candidates = []
    for key in ["jabatan", "jabatan1", "jabatan_akhir", "office", "office1"]:
        v = extract_param_line(wt, [key])
        if v:
            jab_candidates.append(normalize_text(v))
    out["jabatan"] = ", ".join(dict.fromkeys([x for x in jab_candidates if x]))  # unique order

    # Masa / tahun jabatan
    masa = first_nonempty(
        extract_param_line(wt, ["masa_jabatan", "tahun_jabatan", "term_start", "term_end", "years_active", "periode"]),
    )
    out["tahun_jabatan"] = normalize_text(masa) if masa else ""

    # Daerah / dapil / konstituensi
    daerah = first_nonempty(
        extract_param_line(wt, ["daerah", "dapil", "daerah_pemilihan", "konstituensi", "constituency"])
    )
    out["daerah_jabatan"] = normalize_text(daerah) if daerah else ""

    # --- Fallback lewat HTML jika kosong ---
    if html_render:
        soup = BeautifulSoup(html_render, "html.parser")
        # ambil infobox (table with class infobox)
        box = soup.find("table", class_=lambda c: c and "infobox" in c)
        def cell_text(el):
            return normalize_text(el.get_text(" ", strip=True)) if el else ""
        if box:
            trs = box.find_all("tr")
            # nama di judul infobox
            if not out["nama"]:
                cap = box.find("caption")
                out["nama"] = cell_text(cap)

            for tr in trs:
                th = tr.find("th")
                td = tr.find("td")
                if not th or not td:
                    continue
                key = cell_text(th).lower()
                val = cell_text(td)

                def set_if_empty(field, value):
                    if not out[field] and value:
                        out[field] = value

                if "lahir" in key and not out["tanggal_lahir"]:
                    # sering berisi tempat, tanggal
                    # ambil tanggal-like
                    m = re.search(r"(\d{1,2}\s+[A-Za-zÀ-ÿ]+\.?\s+\d{4}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})", val)
                    out["tanggal_lahir"] = m.group(1) if m else val

                if any(k in key for k in ["orang tua", "orangtua", "ayah", "ibu", "parent"]):
                    set_if_empty("orang_tua", val)

                if any(k in key for k in ["pasangan", "suami", "istri"]):
                    set_if_empty("suami_istri", val)

                if "anak" in key:
                    set_if_empty("anak", val)

                if any(k in key for k in ["kerabat", "keluarga"]):
                    set_if_empty("kerabat_keluarga_besar", val)

                if "partai" in key:
                    set_if_empty("partai", val)

                if any(k in key for k in ["masa jabatan", "menjabat", "periode", "term", "sejak", "hingga", "tahun"]):
                    set_if_empty("tahun_jabatan", val)

                if any(k in key for k in ["jabatan", "kedudukan", "office", "member of"]):
                    set_if_empty("jabatan", val)

                if any(k in key for k in ["daerah pemilihan", "dapil", "konstituensi", "constituency", "daerah"]):
                    set_if_empty("daerah_jabatan", val)

    # Final sentuhan
    for k in list(out.keys()):
        out[k] = strip_markup(out[k])

    return out

# ============= IO: baca input nama =============

POSSIBLE_NAME_COLS = ["nama", "Nama", "NAMA", "name", "Name", "full_name", "Full Name"]

def read_names(path: str, sheet_name: Optional[str], name_col: Optional[str]) -> List[str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Tidak menemukan file input: {path}")

    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        df = pd.read_excel(path, sheet_name=sheet_name or 0)
    else:
        df = pd.read_csv(path)

    # tebak kolom nama jika tidak ditentukan
    col = name_col
    if not col:
        for c in POSSIBLE_NAME_COLS:
            if c in df.columns:
                col = c
                break
        if not col:
            # fallback: kolom pertama
            col = df.columns[0]

    names = []
    for x in df[col].astype(str).tolist():
        x = (x or "").strip()
        if x:
            names.append(x)
    return names

# ============= Main scraping loop =============

def scrape_one(name: str) -> Dict[str, str]:
    result = {
        "nama_input": name,
        "wiki_title": "",
        "nama": "",
        "tanggal_lahir": "",
        "orang_tua": "",
        "suami_istri": "",
        "anak": "",
        "kerabat_keluarga_besar": "",
        "partai": "",
        "tahun_jabatan": "",
        "jabatan": "",
        "daerah_jabatan": "",
        "source_url": "",
        "status": "ok",
        "error": ""
    }
    try:
        title = try_titles_for(name)
        if not title:
            raise NotFound("Halaman tidak ditemukan")
        result["wiki_title"] = title
        wt, html_render = fetch_wikitext(title)
        parsed = parse_infobox_fields(wt, html_render)
        result.update(parsed)
        result["source_url"] = f"{WIKI_BASE}/{title}"
        # isi nama default bila kosong
        if not result["nama"]:
            result["nama"] = name
    except Exception as e:
        result["status"] = "fail"
        result["error"] = str(e)
    return result

def main():
    ap = argparse.ArgumentParser(description="Scrape data DPR RI dari Wikipedia Indonesia (infobox & wikitext).")
    ap.add_argument("--input", required=True, help="Path file input Excel/CSV berisi kolom nama")
    ap.add_argument("--sheet-name", default=None, help="Nama sheet (jika Excel). Default sheet pertama")
    ap.add_argument("--name-col", default=None, help="Nama kolom yang berisi 'Nama'. Jika kosong akan ditebak")
    ap.add_argument("--out", default="output/dpr_ri_2024_2029_scraped.xlsx", help="Path file output Excel")
    ap.add_argument("--sleep", type=float, default=0.7, help="Jedah (detik) antar request untuk sopan ke Wikipedia")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    names = read_names(args.input, args.sheet_name, args.name_col)
    rows = []
    for nm in tqdm(names, desc="Scraping"):
        rows.append(scrape_one(nm))
        time.sleep(max(0.0, args.sleep))

    df = pd.DataFrame(rows, columns=[
        "nama_input", "wiki_title", "nama", "tanggal_lahir",
        "orang_tua", "suami_istri", "anak", "kerabat_keluarga_besar",
        "partai", "tahun_jabatan", "jabatan", "daerah_jabatan",
        "source_url", "status", "error"
    ])
    df.to_excel(args.out, index=False)
    print(f"Selesai. Tersimpan: {args.out}")

if __name__ == "__main__":
    main()
