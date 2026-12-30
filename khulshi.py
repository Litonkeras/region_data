import io
import os
import re
import zipfile
from html.parser import HTMLParser
import numpy as np
import pandas as pd
import pdfplumber
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from google import genai
    HAS_GENAI = True
except Exception:
    HAS_GENAI = False

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SDI Multi-Branch & Staff MoM Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.title("📊 SDI শাখা ও স্টাফভিত্তিক পূর্ববর্তী বনাম বর্তমান মাস তুলনা")

MANUAL_DEFAULTS = {
    "Member": ("476", "484"),
    "Savings": ("4005185", "4114722"),
    "Loan Outstanding": ("20629769.37", "20641123.35"),
    "Total Due (Total)": ("4188184.42", "4686909.28"),
    "OTR Curr (Avg %)": ("100", "76.41"),
    "PAR Curr (Avg %)": ("", "37.34"),
}


# ---------------------------------------------------------------------------
# Grid-Aware HTML Table Parser (No lxml required)
# ---------------------------------------------------------------------------
class _GridHTMLTableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self.header_texts: list[str] = []
        self._in_header_div = False
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._grid: list[list[str]] = []
        self._span_carry: dict[tuple[int, int], str] = {}
        self._row_idx = 0
        self._cell_buf: list[str] = []
        self._cell_colspan = 1
        self._cell_rowspan = 1

    def _place_cell(self, row_idx: int, text: str, colspan: int, rowspan: int):
        while len(self._grid) <= row_idx:
            self._grid.append([])
        row = self._grid[row_idx]
        col_idx = 0

        def ensure_col(r_idx: int, c_idx: int):
            while len(self._grid) <= r_idx:
                self._grid.append([])
            while len(self._grid[r_idx]) <= c_idx:
                self._grid[r_idx].append("")

        while True:
            ensure_col(row_idx, col_idx)
            if (row_idx, col_idx) in self._span_carry:
                row[col_idx] = self._span_carry.pop((row_idx, col_idx))
                col_idx += 1
            elif row[col_idx] != "":
                col_idx += 1
            else:
                break

        for dc in range(colspan):
            for dr in range(rowspan):
                target_r = row_idx + dr
                target_c = col_idx + dc
                ensure_col(target_r, target_c)
                if dr == 0:
                    self._grid[target_r][target_c] = text
                else:
                    self._span_carry[(target_r, target_c)] = text

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        attr_map = {str(k).lower(): v for k, v in attrs}
        if t == "div" and "report-header" in str(attr_map.get("class", "")):
            self._in_header_div = True
        if t == "table":
            self._in_table = True
            self._grid = []
            self._span_carry = {}
            self._row_idx = 0
        elif self._in_table and t == "tr":
            self._in_row = True
        elif self._in_row and t in ("td", "th"):
            self._in_cell = True
            self._cell_buf = []
            try:
                self._cell_colspan = max(1, int(str(attr_map.get("colspan", "1")).strip()))
            except ValueError:
                self._cell_colspan = 1
            try:
                self._cell_rowspan = max(1, int(str(attr_map.get("rowspan", "1")).strip()))
            except ValueError:
                self._cell_rowspan = 1

    def handle_endtag(self, tag):
        t = tag.lower()
        if t == "div" and self._in_header_div:
            self._in_header_div = False
        elif self._in_cell and t in ("td", "th"):
            txt = re.sub(r"\s+", " ", "".join(self._cell_buf)).strip()
            self._place_cell(self._row_idx, txt, self._cell_colspan, self._cell_rowspan)
            self._in_cell = False
        elif self._in_row and t == "tr":
            pending = [k for k in self._span_carry if k[0] == self._row_idx]
            for r_i, c_i in sorted(pending):
                val = self._span_carry.pop((r_i, c_i))
                while len(self._grid[r_i]) <= c_i:
                    self._grid[r_i].append("")
                if self._grid[r_i][c_i] == "":
                    self._grid[r_i][c_i] = val
            self._row_idx += 1
            self._in_row = False
        elif self._in_table and t == "table":
            cleaned = [r for r in self._grid if any(c.strip() for c in r)]
            if cleaned:
                max_cols = max(len(r) for r in cleaned)
                padded = [r + [""] * (max_cols - len(r)) for r in cleaned]
                self.tables.append(padded)
            self._in_table = False
            self._grid = []
            self._span_carry = {}

    def handle_data(self, data):
        if self._in_cell:
            self._cell_buf.append(data)
        elif self._in_header_div:
            s = re.sub(r"\s+", " ", data).strip()
            if s:
                self.header_texts.append(s)


def _parse_html_tables_stdlib(html_text: str) -> tuple[list[pd.DataFrame], str]:
    parser = _GridHTMLTableParser()
    parser.feed(html_text)
    dfs = [pd.DataFrame(tbl) for tbl in parser.tables if tbl]
    header_info = " | ".join(dict.fromkeys(parser.header_texts))[:300]
    return dfs, header_info


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _is_missing_scalar(val) -> bool:
    if val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return bool(np.isnan(val))
    return False


def _parse_typed_number(raw_val) -> float:
    if _is_missing_scalar(raw_val):
        return np.nan
    s = str(raw_val).strip()
    if not s or s in {"-", "—", "nan", "None"}:
        return np.nan
    s = s.replace(",", "")
    s = re.sub(r"[^\d.\-]", "", s)
    if s.count(".") > 1:
        parts = s.split(".")
        s = "".join(parts[:-1]) + "." + parts[-1]
    try:
        return float(s)
    except ValueError:
        return np.nan


def to_num(val) -> float:
    return _parse_typed_number(val)


def fmt2(val) -> str:
    if val is None or pd.isna(val):
        return "-"
    return f"{float(val):,.2f}"


def find_col(cols, cands: list[str]):
    norm = {}
    for c in cols:
        if _is_missing_scalar(c):
            continue
        key = re.sub(r"[^a-z0-9]", "", str(c).lower())
        if key and key not in norm:
            norm[key] = c
    for cand in cands:
        k = re.sub(r"[^a-z0-9]", "", str(cand).lower())
        if k in norm:
            return norm[k]
    for k, orig in norm.items():
        if any(re.sub(r"[^a-z0-9]", "", str(cand).lower()) in k for cand in cands):
            return orig
    return None


def _safe_growth(curr: pd.Series, prev: pd.Series) -> pd.Series:
    curr_num = pd.to_numeric(curr, errors="coerce")
    prev_num = pd.to_numeric(prev, errors="coerce")
    mask = prev_num.notna() & (prev_num > 0) & curr_num.notna()
    out = pd.Series(np.nan, index=curr_num.index, dtype="float64")
    out.loc[mask] = ((curr_num.loc[mask] - prev_num.loc[mask]) / prev_num.loc[mask]) * 100.0
    return out.round(2)


def _row_text_lower(values) -> str:
    parts = []
    for x in values:
        if not _is_missing_scalar(x) and pd.notna(x):
            parts.append(str(x).strip().lower())
    return " ".join(parts)


def extract_due_otr_par_smart(line: str, nums: list[float]):
    m = re.search(
        r"(?P<due>-?\d[\d,]*\.\d{2})\s+(?P<otr>\d{1,3}\.\d{2})\s+(?P<par>\d{1,3}\.\d{2})\s*$",
        line.strip(),
    )
    if m:
        return to_num(m.group("due")), float(m.group("otr")), float(m.group("par"))

    decimals = [to_num(x) for x in re.findall(r"-?\d[\d,]*\.\d{2}", line)]
    decimals = [x for x in decimals if not np.isnan(x)]
    otr = decimals[-2] if len(decimals) >= 2 and 0 <= decimals[-2] <= 120 else np.nan
    par = decimals[-1] if len(decimals) >= 1 and 0 <= decimals[-1] <= 100 else np.nan
    due = decimals[-3] if len(decimals) >= 3 else (nums[-3] if len(nums) >= 3 else np.nan)
    return due, otr, par


def _detect_due_total_cols(df: pd.DataFrame) -> tuple[int, int]:
    r0 = pd.Series(df.iloc[0].tolist()).ffill().map(lambda x: "" if _is_missing_scalar(x) else str(x).strip().lower()).tolist()
    r1 = (
        pd.Series(df.iloc[min(1, len(df) - 1)].tolist())
        .ffill()
        .map(lambda x: "" if _is_missing_scalar(x) else str(x).strip().lower())
        .tolist()
    )
    prev_candidates = [i for i, (h0, h1) in enumerate(zip(r0, r1)) if "previous" in h0 and "total" in h1]
    curr_candidates = [i for i, (h0, h1) in enumerate(zip(r0, r1)) if "current" in h0 and "total" in h1]

    due_prev_col = prev_candidates[-1] if prev_candidates else 18
    due_curr_col = curr_candidates[-1] if curr_candidates else 24

    sample_rows = df.iloc[4 : min(len(df), 12)]
    if not sample_rows.empty:
        if due_prev_col >= df.shape[1] or sample_rows.iloc[:, due_prev_col].map(to_num).notna().sum() == 0:
            due_prev_col = 18 if df.shape[1] > 18 else max(0, df.shape[1] - 7)
        if due_curr_col >= df.shape[1] or sample_rows.iloc[:, due_curr_col].map(to_num).notna().sum() == 0:
            due_curr_col = 24 if df.shape[1] > 24 else max(0, df.shape[1] - 3)
    return due_prev_col, due_curr_col


def _extract_branch_from_header(header_info: str, fallback: str) -> str:
    m = re.search(r"Branch(?:\s*Name\s*&?\s*Code)?\s*:\s*([^|]+)", header_info, flags=re.I)
    if m and m.group(1).strip():
        return f"{fallback} — {m.group(1).strip()}"
    return fallback


# ---------------------------------------------------------------------------
# Universal Tabular / XLS / HTML / PDF Readers
# ---------------------------------------------------------------------------
def _is_xlsx_zip(file_bytes: bytes) -> bool:
    if not file_bytes.startswith(b"PK"):
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
            names = set(zf.namelist())
            return "xl/workbook.xml" in names or any(n.startswith("xl/") for n in names)
    except Exception:
        return False


def _read_any_tabular_sheets(file_bytes: bytes, file_name: str) -> tuple[list[tuple[str, pd.DataFrame]], list[str]]:
    name_lower = file_name.lower()
    base_name = file_name.rsplit(".", 1)[0]
    sheets: list[tuple[str, pd.DataFrame]] = []
    notes: list[str] = []

    if _is_xlsx_zip(file_bytes):
        try:
            xl = pd.ExcelFile(io.BytesIO(file_bytes), engine="openpyxl")
            for sh in xl.sheet_names:
                sheets.append((f"{base_name} [{sh}]", xl.parse(sh, header=None)))
            return sheets, notes
        except Exception as exc:
            notes.append(f"openpyxl error: {exc}")

    if file_bytes.startswith(b"\xd0\xcf\x11\xe0"):
        try:
            xl = pd.ExcelFile(io.BytesIO(file_bytes), engine="xlrd")
            for sh in xl.sheet_names:
                sheets.append((f"{base_name} [{sh}]", xl.parse(sh, header=None)))
            return sheets, notes
        except Exception as exc:
            notes.append(f"xlrd error: {exc}")

    decoded_variants = []
    for enc in ("utf-8-sig", "utf-16", "utf-16le", "utf-16be", "cp1252", "latin1"):
        try:
            txt = file_bytes.decode(enc, errors="ignore")
            if txt.strip():
                decoded_variants.append((enc, txt))
        except Exception:
            continue

    for enc, txt in decoded_variants:
        low_txt = txt[:4000].lower()
        if any(tok in low_txt for tok in ("<html", "<table", "<!doctype", "scroll-report", "<tr", "<td")):
            dfs, hdr_info = _parse_html_tables_stdlib(txt)
            if dfs:
                branch_label = _extract_branch_from_header(hdr_info, base_name)
                for idx, tb in enumerate(dfs):
                    if not tb.empty:
                        sheets.append((f"{branch_label} [HTML#{idx + 1}]", tb))
                return sheets, notes
            notes.append(f"HTML({enc}) detected but 0 tables extracted")
            break

    if name_lower.endswith(".csv"):
        try:
            return [(base_name, pd.read_csv(io.BytesIO(file_bytes), header=None, on_bad_lines="skip"))], notes
        except Exception as exc:
            notes.append(f"csv error: {exc}")
    if name_lower.endswith(".tsv"):
        try:
            return [(base_name, pd.read_csv(io.BytesIO(file_bytes), sep="\t", header=None, on_bad_lines="skip"))], notes
        except Exception as exc:
            notes.append(f"tsv error: {exc}")

    for enc, txt in decoded_variants:
        sample = txt[:4096]
        if "<" in sample and ">" in sample:
            continue
        if any(sep in sample for sep in ("\t", ",", ";", "|")):
            try:
                tb = pd.read_csv(io.StringIO(txt), sep=None, engine="python", header=None, on_bad_lines="skip")
                if tb.shape[1] >= 2:
                    return [(f"{base_name} [{enc}]", tb)], notes
            except Exception as exc:
                notes.append(f"csv_auto({enc}) error: {exc}")

    return sheets, notes


def _extract_matrix_from_sheet(raw_df: pd.DataFrame, branch_label: str) -> pd.DataFrame:
    if raw_df.shape[0] < 3 or raw_df.shape[1] < 6:
        return pd.DataFrame()
    header_end = 2
    for i in range(min(8, len(raw_df))):
        row_low = _row_text_lower(raw_df.iloc[i].tolist())
        if ("prev" in row_low or "previous" in row_low) and ("curr" in row_low or "current" in row_low):
            header_end = i
    data_start = header_end + 1
    if data_start < len(raw_df):
        sub_vals = [str(x).strip() for x in raw_df.iloc[data_start].tolist() if not _is_missing_scalar(x) and pd.notna(x)]
        if sub_vals and all(v.isdigit() for v in sub_vals[: min(5, len(sub_vals))]):
            data_start += 1

    due_prev_col, due_curr_col = _detect_due_total_cols(raw_df)
    otr_col = 25 if raw_df.shape[1] > 25 else max(0, raw_df.shape[1] - 2)
    par_col = 26 if raw_df.shape[1] > 26 else max(0, raw_df.shape[1] - 1)

    rows = []
    for idx in range(data_start, len(raw_df)):
        row = raw_df.iloc[idx]
        name_raw = row.iloc[0]
        if _is_missing_scalar(name_raw) or pd.isna(name_raw):
            continue
        name = str(name_raw).strip()
        if not name or name.lower() in {"total", "grand total", "changes", "branch total", "nan", "*1", "*2"}:
            continue

        mem_prev = to_num(row.iloc[1]) if len(row) > 1 else np.nan
        mem_curr = to_num(row.iloc[2]) if len(row) > 2 else np.nan
        sav_prev = to_num(row.iloc[5]) if len(row) > 5 else np.nan
        sav_curr = to_num(row.iloc[6]) if len(row) > 6 else np.nan
        loan_prev = to_num(row.iloc[7]) if len(row) > 7 else np.nan
        loan_curr = to_num(row.iloc[8]) if len(row) > 8 else np.nan
        due_prev_tot = to_num(row.iloc[due_prev_col]) if len(row) > due_prev_col else np.nan
        due_curr_tot = to_num(row.iloc[due_curr_col]) if len(row) > due_curr_col else np.nan
        otr_curr = to_num(row.iloc[otr_col]) if len(row) > otr_col else np.nan
        par_curr = to_num(row.iloc[par_col]) if len(row) > par_col else np.nan

        if all(pd.isna(x) for x in [mem_prev, mem_curr, sav_prev, sav_curr, loan_curr, due_curr_tot]):
            continue

        rows.append({
            "Branch": str(branch_label),
            "Period": "Prev vs Curr",
            "Field Officer Name": name,
            "Member_Prev": mem_prev,
            "Member_Curr": mem_curr,
            "Savings_Prev": sav_prev,
            "Savings_Curr": sav_curr,
            "Loan_Prev": loan_prev,
            "Loan_Curr": loan_curr,
            "Due_Prev_Total": due_prev_tot,
            "Total_Due_Curr": due_curr_tot,
            "OTR_Curr": otr_curr,
            "PAR_Curr": par_curr,
        })
    return pd.DataFrame(rows)


def _extract_flat_from_sheet(raw_df: pd.DataFrame, branch_label: str) -> pd.DataFrame:
    if raw_df.shape[0] < 2:
        return pd.DataFrame()
    header_idx = 0
    for i in range(min(10, len(raw_df))):
        row_txt = _row_text_lower(raw_df.iloc[i].tolist())
        if any(k in row_txt for k in ["officer", "name", "member", "savings", "loan", "otr", "par", "due"]):
            header_idx = i
            break

    header_row = [
        f"col_{i}" if _is_missing_scalar(x) or pd.isna(x) or not str(x).strip() else str(x).strip()
        for i, x in enumerate(raw_df.iloc[header_idx].tolist())
    ]
    df = raw_df.iloc[header_idx + 1 :].copy()
    if df.empty:
        return pd.DataFrame()
    df.columns = header_row

    def col_or_series(col_name, numeric: bool = False):
        if col_name is None or col_name not in df.columns:
            return (
                pd.Series(np.nan, index=df.index, dtype="float64")
                if numeric
                else pd.Series("Unknown", index=df.index, dtype="object")
            )
        s = df[col_name]
        return s.map(to_num) if numeric else s.map(lambda x: "Unknown" if _is_missing_scalar(x) or pd.isna(x) else str(x).strip())

    out = pd.DataFrame({
        "Branch": pd.Series(str(branch_label), index=df.index, dtype="object"),
        "Period": pd.Series("Uploaded Tabular", index=df.index, dtype="object"),
        "Field Officer Name": col_or_series(find_col(df.columns, ["fieldofficername", "officername", "staffname", "name"]), False),
        "Member_Prev": col_or_series(find_col(df.columns, ["memberprev", "prevmember", "prev"]), True),
        "Member_Curr": col_or_series(find_col(df.columns, ["membercurr", "currmember", "member"]), True),
        "Savings_Prev": col_or_series(find_col(df.columns, ["savingsprev", "prevsavings"]), True),
        "Savings_Curr": col_or_series(find_col(df.columns, ["savingscurr", "currsavings", "savings"]), True),
        "Loan_Prev": col_or_series(find_col(df.columns, ["loanprev", "prevloan"]), True),
        "Loan_Curr": col_or_series(find_col(df.columns, ["loancurr", "loan"]), True),
        "Due_Prev_Total": col_or_series(find_col(df.columns, ["dueprev", "totaldueprevious", "previousdue"]), True),
        "Total_Due_Curr": col_or_series(find_col(df.columns, ["totalduecurrent", "totaldue", "due"]), True),
        "OTR_Curr": col_or_series(find_col(df.columns, ["otrcurr", "otr"]), True),
        "PAR_Curr": col_or_series(find_col(df.columns, ["parcurr", "par"]), True),
    })
    num_cols = ["Member_Prev", "Member_Curr", "Savings_Prev", "Savings_Curr", "Loan_Prev", "Loan_Curr", "Total_Due_Curr"]
    return out[out[num_cols].notna().any(axis=1)].copy()


def _fallback_numeric_rows(raw_df: pd.DataFrame, branch_label: str) -> pd.DataFrame:
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    rows = []
    for idx, row in raw_df.iterrows():
        vals = [
            str(x).strip()
            for x in row.tolist()
            if not _is_missing_scalar(x) and pd.notna(x) and str(x).strip()
        ]
        if len(vals) < 2:
            continue
        valid_nums = [n for n in (to_num(x) for x in vals) if pd.notna(n)]
        if len(valid_nums) < 2:
            continue
        label = vals[0] if re.search(r"[A-Za-z\u0980-\u09FF]", vals[0]) else f"Row_{idx + 1}"
        rows.append({
            "Branch": str(branch_label),
            "Period": "Mobile/Fallback",
            "Field Officer Name": label,
            "Member_Prev": valid_nums[0],
            "Member_Curr": valid_nums[1],
            "Savings_Prev": valid_nums[2] if len(valid_nums) > 2 else np.nan,
            "Savings_Curr": valid_nums[3] if len(valid_nums) > 3 else np.nan,
            "Loan_Prev": valid_nums[4] if len(valid_nums) > 4 else np.nan,
            "Loan_Curr": valid_nums[5] if len(valid_nums) > 5 else np.nan,
            "Due_Prev_Total": np.nan,
            "Total_Due_Curr": valid_nums[-3] if len(valid_nums) >= 3 else np.nan,
            "OTR_Curr": valid_nums[-2] if len(valid_nums) >= 2 else np.nan,
            "PAR_Curr": valid_nums[-1] if len(valid_nums) >= 1 else np.nan,
        })
    return pd.DataFrame(rows)


def _parse_pdf_tables_fallback(pdf_pages, branch_name: str, period: str) -> list[dict]:
    rows = []
    for page in pdf_pages:
        tables = page.extract_tables() or []
        for tb in tables:
            for r in tb:
                cells = [re.sub(r"\s+", " ", str(c or "")).strip() for c in r]
                non_empty = [c for c in cells if c]
                if len(non_empty) < 3:
                    continue
                head_low = " ".join(non_empty[:2]).lower()
                if head_low.startswith(("total", "changes", "sl", "branch", "periodical", "code")):
                    continue

                name = next(
                    (c for c in non_empty if re.search(r"[A-Za-z\u0980-\u09FF]{2,}", c) and not re.fullmatch(r"[\d\W]+", c)),
                    "",
                )
                if not name:
                    continue

                nums = [n for n in (to_num(c) for c in non_empty) if not np.isnan(n)]
                if len(nums) < 2:
                    continue

                rows.append({
                    "Branch": str(branch_name),
                    "Period": period,
                    "Field Officer Name": name,
                    "Member_Prev": nums[0],
                    "Member_Curr": nums[1],
                    "Savings_Prev": nums[2] if len(nums) > 2 else np.nan,
                    "Savings_Curr": nums[3] if len(nums) > 3 else np.nan,
                    "Loan_Prev": nums[4] if len(nums) > 4 else np.nan,
                    "Loan_Curr": nums[5] if len(nums) > 5 else np.nan,
                    "Due_Prev_Total": np.nan,
                    "Total_Due_Curr": nums[-3] if len(nums) >= 3 else np.nan,
                    "OTR_Curr": nums[-2] if len(nums) >= 2 else np.nan,
                    "PAR_Curr": nums[-1] if len(nums) >= 1 else np.nan,
                })
    return rows


@st.cache_data(show_spinner=False)
def parse_sdi_pdf_cached(file_bytes: bytes, file_name: str) -> tuple[pd.DataFrame, str]:
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        pages = pdf.pages
        text = "\n".join(p.extract_text(layout=True) or p.extract_text() or "" for p in pages)
        if not text.strip():
            return pd.DataFrame(), "PDF-এ কোনো টেক্সট পাওয়া যায়নি (সম্ভবত স্ক্যান/ইমেজ PDF)।"

        m_branch = re.search(r"Branch\s*(?:Name\s*&?\s*Code)?\s*[:\-]\s*(.+)", text, flags=re.I)
        branch_name = m_branch.group(1).splitlines()[0].strip() if m_branch else file_name.rsplit(".", 1)[0]
        m_period = re.search(
            r"(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\s*(?:To|Το|to|-)\s*\d{1,2}[-/]\d{1,2}[-/]\d{2,4})",
            text,
        )
        period = m_period.group(1).strip() if m_period else "Current Period"

        lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines() if ln.strip()]
        fo_rows = []

        fo_pattern = re.compile(
            r"^(?:\d+\s+)?(?:[A-Za-z0-9_-]{2,8}\s+)?([A-Za-z\u0980-\u09FF][A-Za-z\u0980-\u09FF .'-]{1,60}?)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+(-?\d[\d,\.\s-]*)$"
        )
        for ln in lines:
            low = ln.lower()
            if low.startswith(("total", "changes", "sl.", "periodical", "branch name", "page ")):
                continue
            m = fo_pattern.match(ln)
            if not m:
                continue
            name, mem_1, mem_2, rest = m.groups()
            clean_name = re.sub(r"\s+", " ", name).strip(" -|")
            if not clean_name or re.fullmatch(r"[\d\W]+", clean_name):
                continue
            nums = [n for n in (to_num(x) for x in re.findall(r"-?\d[\d,]*\.\d{2}|-?\d+", rest)) if not np.isnan(n)]
            total_due_curr, otr, par = extract_due_otr_par_smart(ln, nums)
            fo_rows.append({
                "Branch": str(branch_name),
                "Period": period,
                "Field Officer Name": clean_name,
                "Member_Prev": float(mem_2),
                "Member_Curr": float(mem_1),
                "Savings_Prev": nums[0] if len(nums) > 0 else np.nan,
                "Savings_Curr": nums[1] if len(nums) > 1 else np.nan,
                "Loan_Prev": nums[2] if len(nums) > 2 else np.nan,
                "Loan_Curr": nums[3] if len(nums) > 3 else np.nan,
                "Due_Prev_Total": np.nan,
                "Total_Due_Curr": total_due_curr,
                "OTR_Curr": otr,
                "PAR_Curr": par,
            })

        if not fo_rows:
            fo_rows = _parse_pdf_tables_fallback(pages, branch_name, period)

        if not fo_rows:
            for ln in lines:
                low = ln.lower()
                if low.startswith(("total", "changes", "branch", "periodical", "sl.")):
                    continue
                nums = [n for n in (to_num(x) for x in re.findall(r"-?\d[\d,]*\.\d{2}|-?\d+", ln)) if not np.isnan(n)]
                name_match = re.search(r"([A-Za-z\u0980-\u09FF]{2,}(?:\s+[A-Za-z\u0980-\u09FF.]+){0,4})", ln)
                if len(nums) >= 3 and name_match:
                    fo_rows.append({
                        "Branch": str(branch_name),
                        "Period": period,
                        "Field Officer Name": name_match.group(1).strip(),
                        "Member_Prev": nums[0],
                        "Member_Curr": nums[1],
                        "Savings_Prev": nums[2] if len(nums) > 2 else np.nan,
                        "Savings_Curr": nums[3] if len(nums) > 3 else np.nan,
                        "Loan_Prev": nums[4] if len(nums) > 4 else np.nan,
                        "Loan_Curr": nums[5] if len(nums) > 5 else np.nan,
                        "Due_Prev_Total": np.nan,
                        "Total_Due_Curr": nums[-3],
                        "OTR_Curr": nums[-2],
                        "PAR_Curr": nums[-1],
                    })

    debug_info = f"Pages={len(pages)} | ExtractedRows={len(fo_rows)}\n" + text[:1500]
    return pd.DataFrame(fo_rows), debug_info


@st.cache_data(show_spinner=False)
def parse_tabular_cached(file_bytes: bytes, file_name: str) -> tuple[pd.DataFrame, str]:
    sheets, notes = _read_any_tabular_sheets(file_bytes, file_name)
    if not sheets:
        diag = f"bytes={len(file_bytes)}, head={file_bytes[:24]!r}"
        return pd.DataFrame(), "Sheet/Table read failed\n" + "\n".join(notes + [diag])
    preview_lines = [f"Sheets: {[s[0] for s in sheets]}", sheets[0][1].head(5).to_string()]
    collected = []
    for label, raw_df in sheets:
        if raw_df is None or raw_df.empty:
            continue
        mat = _extract_matrix_from_sheet(raw_df, label)
        if not mat.empty:
            collected.append(mat)
            continue
        flat = _extract_flat_from_sheet(raw_df, label)
        if not flat.empty:
            collected.append(flat)
    if not collected:
        for label, raw_df in sheets:
            fb = _fallback_numeric_rows(raw_df, label)
            if not fb.empty:
                collected.append(fb)
    if not collected:
        return pd.DataFrame(), "\n".join(preview_lines)
    return pd.concat(collected, ignore_index=True), "\n".join(preview_lines)


def _extract_uploaded_frames(file_bytes: bytes, file_name: str) -> list[tuple[pd.DataFrame, str]]:
    if file_name.lower().endswith(".zip") and zipfile.is_zipfile(io.BytesIO(file_bytes)):
        out = []
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
            for member in zf.namelist():
                if member.endswith("/"):
                    continue
                m_bytes = zf.read(member)
                if member.lower().endswith(".pdf") or m_bytes.startswith(b"%PDF-"):
                    df_fo, prev = parse_sdi_pdf_cached(m_bytes, member)
                else:
                    df_fo, prev = parse_tabular_cached(m_bytes, member)
                out.append((df_fo, f"{file_name} -> {member}: {prev}"))
        return out

    if file_bytes.startswith(b"%PDF-") or file_name.lower().endswith(".pdf"):
        df_fo, prev = parse_sdi_pdf_cached(file_bytes, file_name)
        return [(df_fo, prev)]

    df_fo, prev = parse_tabular_cached(file_bytes, file_name)
    return [(df_fo, prev)]


# ---------------------------------------------------------------------------
# Metrics, Styling & Summary
# ---------------------------------------------------------------------------
def enrich_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Branch"] = df["Branch"].map(lambda x: "Unknown" if _is_missing_scalar(x) or pd.isna(x) else str(x).strip())
    df["Field Officer Name"] = df["Field Officer Name"].map(
        lambda x: "Unknown" if _is_missing_scalar(x) or pd.isna(x) else str(x).strip()
    )
    for c in [
        "Member_Prev", "Member_Curr", "Savings_Prev", "Savings_Curr",
        "Loan_Prev", "Loan_Curr", "Due_Prev_Total", "Total_Due_Curr",
        "OTR_Curr", "PAR_Curr",
    ]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["Member_Diff"] = df["Member_Curr"] - df["Member_Prev"]
    df["Savings_Diff"] = (df["Savings_Curr"] - df["Savings_Prev"]).round(2)
    df["Savings_Growth_%"] = _safe_growth(df["Savings_Curr"], df["Savings_Prev"])
    df["Loan_Diff"] = (df["Loan_Curr"] - df["Loan_Prev"]).round(2)
    df["Due_Diff"] = (df["Total_Due_Curr"] - df["Due_Prev_Total"]).round(2)
    df["OTR_Gap_pp"] = (df["OTR_Curr"] - 100.0).round(2)
    df["Action_Plan"] = np.where(
        (df["OTR_Curr"] < 85) | (df["PAR_Curr"] > 28),
        "জরুরি মাঠ তদারকি ও বকেয়া আদায় ড্রাইভ",
        np.where(df["OTR_Curr"] < 92, "সাপ্তাহিক কিস্তি ফলোআপ ও সঞ্চয় পুশ", "স্বাভাবিক / ধরে রাখুন"),
    )
    return df


def style_diff(df: pd.DataFrame, cols: list[str]):
    def clr(v):
        if pd.isna(v):
            return ""
        if v > 0:
            return "background-color: #dcfce7; color: #166534; font-weight: 600;"
        if v < 0:
            return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"
        return ""

    existing = [c for c in cols if c in df.columns]
    return df.style.map(clr, subset=existing) if existing else df.style


def build_summary_from_comp(summary_comp: pd.DataFrame, scope_title: str) -> str:
    lookup = summary_comp.set_index("Metric")
    otr_curr = lookup.loc["OTR Curr (Avg %)", "Curr"]
    otr_diff = lookup.loc["OTR Curr (Avg %)", "Diff"]
    par_curr = lookup.loc["PAR Curr (Avg %)", "Curr"]
    due_prev = lookup.loc["Total Due (Total)", "Prev"]
    due_curr = lookup.loc["Total Due (Total)", "Curr"]
    due_diff = lookup.loc["Total Due (Total)", "Diff"]
    mem_diff = lookup.loc["Member", "Diff"]
    sav_diff = lookup.loc["Savings", "Diff"]
    loan_diff = lookup.loc["Loan Outstanding", "Diff"]

    lines = [
        f"#### পরামর্শ ও করণীয় — **{scope_title}**",
        f"- **বর্তমান চিত্র:** OTR **{fmt2(otr_curr)}%** (vs 100%: **{otr_diff:+.2f} pp**), PAR **{fmt2(par_curr)}%**, Total Due **{fmt2(due_prev)} → {fmt2(due_curr)}** (**{due_diff:+.2f}**)।",
        f"- **পূর্ববর্তী বনাম বর্তমান:** সদস্য **{mem_diff:+.0f}**, সঞ্চয় **{sav_diff:+,.2f}**, ঋণস্থিতি **{loan_diff:+,.2f}**।",
    ]
    if pd.notna(otr_curr) and otr_curr < 85:
        lines.append("- **OTR উন্নতির করণীয়:** কিস্তি আদায় বেশ কম; কেন্দ্রভিত্তিক ২ দিন আগে রিমাইন্ডার এবং শাখা ব্যবস্থাপকের সাথে যৌথ মাঠ ভিজিট করুন।")
    elif pd.notna(otr_curr) and otr_curr < 92:
        lines.append("- **OTR উন্নতির করণীয়:** সাপ্তাহিক ওভারডিউ তালিকা আলাদা করে সকালের রুট প্ল্যানে রাখুন।")
    else:
        lines.append("- **OTR ধরে রাখার করণীয়:** ধারাবাহিকতা বজায় রেখে নতুন ঋণ ছাড়ার আগে কিস্তি শৃঙ্খলা যাচাই করুন।")

    if pd.notna(par_curr) and par_curr > 25:
        lines.append("- **PAR কমানোর করণীয়:** PAR ঝুঁকিপূর্ণ; ১৫ দিনের বিশেষ রিকভারি ড্রাইভ ও কেন্দ্র কমিটির মাধ্যমে ফলোআপ করুন।")
    return "\n".join(lines)


def _sync_uploaded_meta(df_all: pd.DataFrame):
    cache = st.session_state.setdefault(
        "uploaded_meta_cache",
        {"branches": [], "staff": [], "periods": []},
    )
    branches = sorted({str(x).strip() for x in df_all["Branch"].dropna().unique() if str(x).strip() and str(x).strip() != "Unknown"})
    staff = sorted({
        str(x).strip()
        for x in df_all["Field Officer Name"].dropna().unique()
        if str(x).strip() and str(x).strip() != "Unknown"
    })
    periods = sorted({str(x).strip() for x in df_all["Period"].dropna().unique() if str(x).strip()}) if "Period" in df_all.columns else []

    cache["branches"] = sorted(set(cache["branches"]) | set(branches))
    cache["staff"] = sorted(set(cache["staff"]) | set(staff))
    cache["periods"] = sorted(set(cache["periods"]) | set(periods))


def build_manual_summary_df() -> tuple[pd.DataFrame, str]:
    st.markdown("### ✍️ ম্যানুয়াল তথ্য টাইপ করুন (Prev বনাম Curr)")

    cache = st.session_state.get("uploaded_meta_cache", {"branches": [], "staff": [], "periods": []})
    branch_presets = ["— আপলোড থেকে নির্বাচন করুন —"] + list(cache.get("branches", []))
    staff_presets = ["— আপলোড থেকে নির্বাচন করুন —"] + list(cache.get("staff", []))
    period_presets = ["— আপলোড থেকে নির্বাচন করুন —"] + list(cache.get("periods", []))

    if not cache.get("branches") and not cache.get("staff") and not cache.get("periods"):
        st.caption("টিপস: আগে **ফাইল আপলোড** মোডে ফাইল দিলে এখানকার প্রিসেটে আপলোড করা ফাইলের শাখা, স্টাফ ও পিরিয়ড চলে আসবে।")

    st.session_state.setdefault("manual_meta_ver", 0)
    st.session_state.setdefault("manual_branch_val", "")
    st.session_state.setdefault("manual_staff_val", "")
    st.session_state.setdefault("manual_period_val", "")

    p1, p2, p3, p4 = st.columns([1.2, 1.2, 1.2, 0.8])
    picked_branch = p1.selectbox("শাখা প্রিসেট", branch_presets, key="preset_branch_sel")
    picked_staff = p2.selectbox("স্টাফ প্রিসেট", staff_presets, key="preset_staff_sel")
    picked_period = p3.selectbox("পিরিয়ড প্রিসেট", period_presets, key="preset_period_sel")

    if p4.button("প্রিসেট বসাও", key="apply_manual_presets"):
        if picked_branch != "— আপলোড থেকে নির্বাচন করুন —":
            st.session_state["manual_branch_val"] = picked_branch
        if picked_staff != "— আপলোড থেকে নির্বাচন করুন —":
            st.session_state["manual_staff_val"] = picked_staff
        if picked_period != "— আপলোড থেকে নির্বাচন করুন —":
            st.session_state["manual_period_val"] = picked_period
        st.session_state["manual_meta_ver"] += 1
        st.rerun()

    ver = st.session_state["manual_meta_ver"]
    m1, m2, m3 = st.columns(3)
    manual_branch = m1.text_input(
        "শাখার নাম (Branch)",
        value=st.session_state["manual_branch_val"],
        placeholder="শাখার নাম লিখুন",
        key=f"manual_branch_input_{ver}",
    )
    manual_staff = m2.text_input(
        "Field Officer Name",
        value=st.session_state["manual_staff_val"],
        placeholder="Field Officer Name লিখুন",
        key=f"manual_staff_input_{ver}",
    )
    manual_period = m3.text_input(
        "পিরিয়ড / মাস",
        value=st.session_state["manual_period_val"],
        placeholder="যেমন: Dec 2026 vs Nov 2026",
        key=f"manual_period_input_{ver}",
    )

    st.session_state["manual_branch_val"] = manual_branch
    st.session_state["manual_staff_val"] = manual_staff
    st.session_state["manual_period_val"] = manual_period

    clean_branch = (manual_branch or "Unspecified Branch").strip()
    clean_staff = (manual_staff or "Unspecified Staff").strip()
    clean_period = (manual_period or "Unspecified Period").strip()

    h1, h2, h3 = st.columns([2.2, 1.5, 1.5])
    h1.markdown("**Metric**")
    h2.markdown("**Prev (কিবোর্ডে টাইপ করুন)**")
    h3.markdown("**Curr (কিবোর্ডে টাইপ করুন)**")

    rows = []
    for metric, (def_prev, def_curr) in MANUAL_DEFAULTS.items():
        c1, c2, c3 = st.columns([2.2, 1.5, 1.5])
        c1.write(metric)
        prev_txt = c2.text_input(f"{metric} Prev", value=def_prev, label_visibility="collapsed", key=f"prev_{metric}")
        curr_txt = c3.text_input(f"{metric} Curr", value=def_curr, label_visibility="collapsed", key=f"curr_{metric}")

        prev = _parse_typed_number(prev_txt)
        curr = _parse_typed_number(curr_txt)

        if metric == "OTR Curr (Avg %)":
            base_prev = 100.00 if pd.isna(prev) else prev
            diff = (curr - base_prev) if pd.notna(curr) else np.nan
            status = "ঘাটতি (vs 100%)" if pd.notna(curr) and curr < base_prev else "লক্ষ্য পূরণ"
            prev_out = base_prev
        elif metric == "PAR Curr (Avg %)":
            diff = (curr - prev) if (pd.notna(curr) and pd.notna(prev)) else curr
            status = "উচ্চ ঝুঁকি" if pd.notna(curr) and curr > 20 else "নিয়ন্ত্রণে"
            prev_out = prev
        else:
            diff = (curr - prev) if (pd.notna(curr) and pd.notna(prev)) else np.nan
            status = (
                ("বৃদ্ধি (ঝুঁকি)" if pd.notna(diff) and diff > 0 else "মনিটর করুন")
                if metric == "Total Due (Total)"
                else ("বৃদ্ধি" if pd.notna(diff) and diff >= 0 else "হ্রাস")
            )
            prev_out = prev

        rows.append({
            "Branch": clean_branch,
            "Field Officer Name": clean_staff,
            "Period": clean_period,
            "Metric": metric,
            "Prev": round(prev_out, 2) if pd.notna(prev_out) else np.nan,
            "Curr": round(curr, 2) if pd.notna(curr) else np.nan,
            "Diff": round(diff, 2) if pd.notna(diff) else np.nan,
            "Status": status,
        })

    comp_df = pd.DataFrame(rows)
    scope_title = f"{clean_branch} — {clean_staff} ({clean_period})"
    return comp_df, scope_title


# ---------------------------------------------------------------------------
# Input Mode Selector
# ---------------------------------------------------------------------------
input_mode = st.radio(
    "তথ্য দেওয়ার মাধ্যম নির্বাচন করুন",
    ["ম্যানুয়াল টাইপ (Manual Entry)", "ফাইল আপলোড (PDF / Excel / CSV)"],
    horizontal=True,
)

summary_comp = None
df_view = None
cols_show = None
df_branch = None
selected_branch = "সব শাখা (All Branches)"
selected_staff_name = "সব স্টাফ (All Staff)"
scope_title = ""

if input_mode == "ম্যানুয়াল টাইপ (Manual Entry)":
    summary_comp, scope_title = build_manual_summary_df()
else:
    uploaded_files = st.file_uploader(
        "এক বা একাধিক PDF / Excel / CSV / HTML / ZIP ফাইল আপলোড করুন",
        type=None,
        accept_multiple_files=True,
        key="mobile_safe_uploader",
    )
    if not uploaded_files:
        st.info("ফাইল না থাকলে উপরে **ম্যানুয়াল টাইপ (Manual Entry)** সিলেক্ট করে সরাসরি তথ্য লিখুন।")
        st.stop()

    frames = []
    previews = {}
    for f in uploaded_files:
        try:
            raw = f.getvalue()
            extracted = _extract_uploaded_frames(raw, f.name)
            prev_chunks = []
            for df_fo, prev in extracted:
                prev_chunks.append(prev)
                if df_fo is not None and not df_fo.empty:
                    frames.append(df_fo)
            previews[f.name] = "\n---\n".join(prev_chunks)
        except Exception as exc:
            st.warning(f"`{f.name}` প্রসেস করতে সমস্যা হয়েছে: {exc}")

    if not frames:
        st.error("আপলোড করা ফাইল থেকে ডেটা পার্স করা যায়নি।")
        for fname, prev in previews.items():
            with st.expander(f"প্রিভিউ: {fname}"):
                st.text(prev[:2000])
        st.stop()

    df_all = enrich_metrics(pd.concat(frames, ignore_index=True))
    _sync_uploaded_meta(df_all)

    branches = sorted(df_all["Branch"].dropna().unique().tolist())
    periods = sorted(df_all["Period"].dropna().unique().tolist()) if "Period" in df_all.columns else []

    f1, f2, f3 = st.columns(3)
    selected_branch = f1.selectbox("শাখা নির্বাচন করুন (Branch)", ["সব শাখা (All Branches)"] + branches)
    df_branch = df_all if selected_branch == "সব শাখা (All Branches)" else df_all[df_all["Branch"] == selected_branch]

    staff_names = ["সব স্টাফ (All Staff)"] + sorted(df_branch["Field Officer Name"].dropna().unique().tolist())
    selected_staff_name = f2.selectbox("Field Officer Name নির্বাচন করুন", staff_names)
    selected_period = f3.selectbox("পিরিয়ড / মাস নির্বাচন করুন", ["সব পিরিয়ড (All Periods)"] + periods)

    df_view = df_branch.copy()
    if selected_staff_name != "সব স্টাফ (All Staff)":
        df_view = df_view[df_view["Field Officer Name"] == selected_staff_name]
    if selected_period != "সব পিরিয়ড (All Periods)" and "Period" in df_view.columns:
        df_view = df_view[df_view["Period"] == selected_period]
    df_view = df_view.copy()

    with st.expander("✏️ নির্বাচিত রেকর্ড/রিপোর্টের Branch, Staff ও Period পরিবর্তন করুন"):
        o1, o2, o3 = st.columns(3)
        rename_branch = o1.text_input("নতুন শাখার নাম", value="" if selected_branch == "সব শাখা (All Branches)" else selected_branch)
        rename_staff = o2.text_input("নতুন Field Officer Name", value="" if selected_staff_name == "সব স্টাফ (All Staff)" else selected_staff_name)
        rename_period = o3.text_input("নতুন পিরিয়ড / মাস", value="" if selected_period == "সব পিরিয়ড (All Periods)" else selected_period)
        if rename_branch.strip():
            df_view["Branch"] = rename_branch.strip()
        if rename_staff.strip():
            df_view["Field Officer Name"] = rename_staff.strip()
        if rename_period.strip():
            df_view["Period"] = rename_period.strip()

    active_branch = rename_branch.strip() if rename_branch.strip() else selected_branch
    active_staff = rename_staff.strip() if rename_staff.strip() else selected_staff_name
    active_period = rename_period.strip() if rename_period.strip() else selected_period
    scope_title = f"{active_branch} — {active_staff} ({active_period})"

    mem_prev, mem_curr = df_view["Member_Prev"].sum(), df_view["Member_Curr"].sum()
    sav_prev, sav_curr = df_view["Savings_Prev"].sum(), df_view["Savings_Curr"].sum()
    loan_prev, loan_curr = df_view["Loan_Prev"].sum(), df_view["Loan_Curr"].sum()
    due_prev = df_view["Due_Prev_Total"].sum(min_count=1)
    due_curr = df_view["Total_Due_Curr"].sum(min_count=1)
    due_diff = (due_curr - due_prev) if pd.notna(due_prev) and pd.notna(due_curr) else np.nan
    otr_curr, par_curr = df_view["OTR_Curr"].mean(), df_view["PAR_Curr"].mean()

    summary_comp = pd.DataFrame([
        {"Metric": "Member", "Prev": round(mem_prev, 2), "Curr": round(mem_curr, 2), "Diff": round(mem_curr - mem_prev, 2), "Status": "বৃদ্ধি" if mem_curr >= mem_prev else "হ্রাস"},
        {"Metric": "Savings", "Prev": round(sav_prev, 2), "Curr": round(sav_curr, 2), "Diff": round(sav_curr - sav_prev, 2), "Status": "বৃদ্ধি" if sav_curr >= sav_prev else "হ্রাস"},
        {"Metric": "Loan Outstanding", "Prev": round(loan_prev, 2), "Curr": round(loan_curr, 2), "Diff": round(loan_curr - loan_prev, 2), "Status": "বৃদ্ধি" if loan_curr >= loan_prev else "হ্রাস"},
        {"Metric": "Total Due (Total)", "Prev": round(due_prev, 2) if pd.notna(due_prev) else np.nan, "Curr": round(due_curr, 2) if pd.notna(due_curr) else np.nan, "Diff": round(due_diff, 2) if pd.notna(due_diff) else np.nan, "Status": "বৃদ্ধি (ঝুঁকি)" if pd.notna(due_diff) and due_diff > 0 else "মনিটর করুন"},
        {"Metric": "OTR Curr (Avg %)", "Prev": 100.00, "Curr": round(otr_curr, 2) if pd.notna(otr_curr) else np.nan, "Diff": round(otr_curr - 100.0, 2) if pd.notna(otr_curr) else np.nan, "Status": "ঘাটতি (vs 100%)" if pd.notna(otr_curr) and otr_curr < 100 else "লক্ষ্য পূরণ"},
        {"Metric": "PAR Curr (Avg %)", "Prev": np.nan, "Curr": round(par_curr, 2) if pd.notna(par_curr) else np.nan, "Diff": round(par_curr, 2) if pd.notna(par_curr) else np.nan, "Status": "উচ্চ ঝুঁকি" if pd.notna(par_curr) and par_curr > 20 else "নিয়ন্ত্রণে"},
    ])

# ---------------------------------------------------------------------------
# 1. Summary Table
# ---------------------------------------------------------------------------
st.markdown(f"### ১. পূর্ববর্তী বনাম বর্তমান মাস তুলনা ({scope_title})")
st.dataframe(
    style_diff(summary_comp, ["Diff"]),
    use_container_width=True,
    column_config={
        "Prev": st.column_config.NumberColumn("Prev", format="%.2f"),
        "Curr": st.column_config.NumberColumn("Curr", format="%.2f"),
        "Diff": st.column_config.NumberColumn("Diff", format="%.2f"),
    },
)

# ---------------------------------------------------------------------------
# 2. Staff Breakdown Table (File upload mode)
# ---------------------------------------------------------------------------
if df_view is not None and not df_view.empty:
    st.markdown("### ২. Field Officer Name অনুযায়ী বিস্তারিত তুলনা")
    cols_show = [
        "Branch", "Field Officer Name",
        "Member_Prev", "Member_Curr", "Member_Diff",
        "Savings_Prev", "Savings_Curr", "Savings_Diff", "Savings_Growth_%",
        "Loan_Prev", "Loan_Curr", "Loan_Diff",
        "Due_Prev_Total", "Total_Due_Curr", "Due_Diff",
        "OTR_Curr", "PAR_Curr", "OTR_Gap_pp", "Action_Plan",
    ]
    st.dataframe(
        style_diff(df_view[cols_show], ["Member_Diff", "Savings_Diff", "Savings_Growth_%", "Loan_Diff", "Due_Diff", "OTR_Gap_pp"]),
        use_container_width=True,
        column_config={c: st.column_config.NumberColumn(c, format="%.2f") for c in cols_show if c not in {"Branch", "Field Officer Name", "Action_Plan"}},
    )

    feat_cols = ["Member_Curr", "Savings_Curr", "Loan_Curr", "Total_Due_Curr", "OTR_Curr", "PAR_Curr"]
    ml_data = df_branch[feat_cols].dropna()
    if len(ml_data) >= 4:
        st.markdown("### ৩. Scikit-learn — ঝুঁকি পূর্বাভাস")
        y_reg = (100.0 - ml_data["OTR_Curr"]) + ml_data["PAR_Curr"] * 0.5
        reg_pipe = Pipeline([("scaler", StandardScaler()), ("model", RandomForestRegressor(n_estimators=100, random_state=42))]).fit(ml_data, y_reg)
        pred_df = df_branch.loc[ml_data.index, ["Branch", "Field Officer Name", "OTR_Curr", "PAR_Curr", "Action_Plan"]].copy()
        pred_df["Stress_Index"] = reg_pipe.predict(ml_data).round(2)
        if selected_staff_name != "সব স্টাফ (All Staff)":
            pred_df = pred_df[pred_df["Field Officer Name"] == selected_staff_name]
        st.dataframe(pred_df.sort_values("Stress_Index", ascending=False), use_container_width=True)

# ---------------------------------------------------------------------------
# 4. Summary & Gemini
# ---------------------------------------------------------------------------
st.markdown("### ৪. ঘাটতির করণীয় ও ভবিষ্যৎ পরিকল্পনা সামারি")
st.markdown(build_summary_from_comp(summary_comp, scope_title))

api_key = os.getenv("GEMINI_API_KEY", "")
if st.button("Gemini দিয়ে আরও বিস্তারিত সামারি তৈরি করুন") and HAS_GENAI and api_key:
    client = genai.Client(api_key=api_key)
    prompt = (
        f"স্কোপ: {scope_title}\n"
        f"সামারি:\n{summary_comp.to_csv(index=False)}\n"
        "বাংলায় বুলেট পয়েন্টে পরামর্শ দিন (সংখ্যা ২ ডিজিটে)।"
    )
    st.markdown(client.models.generate_content(model="gemini-2.5-flash", contents=prompt).text)

# ---------------------------------------------------------------------------
# 5. Excel Export
# ---------------------------------------------------------------------------
out_buf = io.BytesIO()
with pd.ExcelWriter(out_buf, engine="openpyxl") as writer:
    summary_comp.to_excel(writer, sheet_name="Summary_Comparison", index=False)
    if df_view is not None and not df_view.empty and cols_show:
        df_view[cols_show].round(2).to_excel(writer, sheet_name="Staff_Comparison", index=False)

st.download_button(
    label="📥 তুলনামূলক রিপোর্ট (Excel) ডাউনলোড করুন",
    data=out_buf.getvalue(),
    file_name="sdi_mom_comparison.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
