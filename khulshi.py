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

DEFAULT_OTR_PREV = 100.0
DEFAULT_PAR_PREV = 0.0

MANUAL_DEFAULTS = {
    "Member": ("476", "484"),
    "Savings": ("4005185", "4114722"),
    "Loan Outstanding": ("20629769.37", "20641123.35"),
    "Total Due (Total)": ("4188184.42", "4686909.28"),
    "OTR Curr (Avg %)": ("100", "76.41"),
    "PAR Curr (Avg %)": ("0", "37.34"),
}

MANUAL_STAFF_TEMPLATE = pd.DataFrame([
    {
        "Branch": "Khulshi",
        "Period": "Manual Entry",
        "Borrower_No": "",
        "Loan_No": "",
        "Field Officer Name": "Staff 1",
        "Member_Prev": 476.0,
        "Member_Curr": 484.0,
        "Savings_Prev": 4005185.0,
        "Savings_Curr": 4114722.0,
        "Loan_Prev": 20629769.37,
        "Loan_Curr": 20641123.35,
        "Due_Prev_Total": 4188184.42,
        "Total_Due_Curr": 4686909.28,
        "OTR_Prev": DEFAULT_OTR_PREV,
        "OTR_Curr": 76.41,
        "PAR_Prev": DEFAULT_PAR_PREV,
        "PAR_Curr": 37.34,
    }
])

COLUMN_ALIASES = {
    "borrower_no": ["borrowerno", "borrowerid", "memberid", "clientid", "pin", "mbrid"],
    "loan_no": ["loanno", "loanid", "accountno", "loanac", "disbursementno"],
    "member_balance": ["memberbalance", "membercurr", "currmember", "member", "activemember"],
    "savings_balance": ["savingsbalance", "savingscurr", "currsavings", "savings"],
    "loan_outstanding": ["loanoutstanding", "loancurr", "outstanding", "loan", "principaloutstanding"],
    "otr": ["otrcurr", "otr", "ontimerecovery", "otrpercent"],
    "par": ["parcurr", "par", "portfolioatrisk", "parpercent"],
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
    parts = [
        str(x).strip().lower()
        for x in values
        if not _is_missing_scalar(x) and pd.notna(x)
    ]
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
            "OTR_Prev": DEFAULT_OTR_PREV,
            "OTR_Curr": otr_curr,
            "PAR_Prev": DEFAULT_PAR_PREV,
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
    df = raw_df.iloc[header_idx + 1 :].copy().reset_index(drop=True)
    if df.empty:
        return pd.DataFrame()
    df.columns = header_row

    def col_or_series(col_name, numeric: bool = False, default_str: str = "Unknown"):
        if col_name is None or col_name not in df.columns:
            return (
                pd.Series(np.nan, index=df.index, dtype="float64")
                if numeric
                else pd.Series(default_str, index=df.index, dtype="object")
            )
        s = df[col_name]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        return (
            s.map(to_num)
            if numeric
            else s.map(lambda x: default_str if _is_missing_scalar(x) or pd.isna(x) else re.sub(r"\.0$", "", str(x).strip()))
        )

    mem_curr = col_or_series(find_col(df.columns, ["membercurr", "currmember"] + COLUMN_ALIASES["member_balance"]), True)
    sav_curr = col_or_series(find_col(df.columns, ["savingscurr", "currsavings"] + COLUMN_ALIASES["savings_balance"]), True)
    loan_curr = col_or_series(find_col(df.columns, ["loancurr"] + COLUMN_ALIASES["loan_outstanding"]), True)

    out = pd.DataFrame({
        "Branch": pd.Series(str(branch_label), index=df.index, dtype="object"),
        "Period": pd.Series("Uploaded Tabular", index=df.index, dtype="object"),
        "Borrower_No": col_or_series(find_col(df.columns, COLUMN_ALIASES["borrower_no"]), False, ""),
        "Loan_No": col_or_series(find_col(df.columns, COLUMN_ALIASES["loan_no"]), False, ""),
        "Field Officer Name": col_or_series(find_col(df.columns, ["fieldofficername", "officername", "staffname", "name"]), False, "Unknown"),
        "Member_Prev": col_or_series(find_col(df.columns, ["memberprev", "prevmember", "prev"]), True),
        "Member_Curr": mem_curr,
        "Savings_Prev": col_or_series(find_col(df.columns, ["savingsprev", "prevsavings"]), True),
        "Savings_Curr": sav_curr,
        "Loan_Prev": col_or_series(find_col(df.columns, ["loanprev", "prevloan"]), True),
        "Loan_Curr": loan_curr,
        "Due_Prev_Total": col_or_series(find_col(df.columns, ["dueprev", "totaldueprevious", "previousdue"]), True),
        "Total_Due_Curr": col_or_series(find_col(df.columns, ["totalduecurrent", "totaldue", "due"]), True),
        "OTR_Prev": pd.Series(DEFAULT_OTR_PREV, index=df.index, dtype="float64"),
        "OTR_Curr": col_or_series(find_col(df.columns, COLUMN_ALIASES["otr"]), True),
        "PAR_Prev": pd.Series(DEFAULT_PAR_PREV, index=df.index, dtype="float64"),
        "PAR_Curr": col_or_series(find_col(df.columns, COLUMN_ALIASES["par"]), True),
    })
    num_cols = ["Member_Prev", "Member_Curr", "Savings_Prev", "Savings_Curr", "Loan_Prev", "Loan_Curr", "Total_Due_Curr", "OTR_Curr", "PAR_Curr"]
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
            "OTR_Prev": DEFAULT_OTR_PREV,
            "OTR_Curr": valid_nums[-2] if len(valid_nums) >= 2 else np.nan,
            "PAR_Prev": DEFAULT_PAR_PREV,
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
                    "OTR_Prev": DEFAULT_OTR_PREV,
                    "OTR_Curr": nums[-2] if len(nums) >= 2 else np.nan,
                    "PAR_Prev": DEFAULT_PAR_PREV,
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
                "OTR_Prev": DEFAULT_OTR_PREV,
                "OTR_Curr": otr,
                "PAR_Prev": DEFAULT_PAR_PREV,
                "PAR_Curr": par,
            })

        if not fo_rows:
            fo_rows = _parse_pdf_tables_fallback(pages, branch_name, period)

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
    df = df.copy().reset_index(drop=True)
    df["Branch"] = df["Branch"].map(lambda x: "Unknown" if _is_missing_scalar(x) or pd.isna(x) else str(x).strip())
    df["Field Officer Name"] = df["Field Officer Name"].map(
        lambda x: "Unknown" if _is_missing_scalar(x) or pd.isna(x) else str(x).strip()
    )
    for c in [
        "Member_Prev", "Member_Curr", "Savings_Prev", "Savings_Curr",
        "Loan_Prev", "Loan_Curr", "Due_Prev_Total", "Total_Due_Curr",
        "OTR_Prev", "OTR_Curr", "PAR_Prev", "PAR_Curr",
    ]:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["OTR_Prev"] = df["OTR_Prev"].fillna(DEFAULT_OTR_PREV)
    df["PAR_Prev"] = df["PAR_Prev"].fillna(DEFAULT_PAR_PREV)

    df["Member_Diff"] = df["Member_Curr"] - df["Member_Prev"]
    df["Savings_Diff"] = (df["Savings_Curr"] - df["Savings_Prev"]).round(2)
    df["Savings_Growth_%"] = _safe_growth(df["Savings_Curr"], df["Savings_Prev"])
    df["Loan_Diff"] = (df["Loan_Curr"] - df["Loan_Prev"]).round(2)
    df["Due_Diff"] = (df["Total_Due_Curr"] - df["Due_Prev_Total"]).round(2)
    df["OTR_Diff"] = (df["OTR_Curr"] - df["OTR_Prev"]).round(2)
    df["PAR_Diff"] = (df["PAR_Curr"] - df["PAR_Prev"]).round(2)
    df["OTR_Gap_pp"] = (df["OTR_Curr"] - DEFAULT_OTR_PREV).round(2)
    df["Action_Plan"] = np.where(
        (df["OTR_Curr"] < 85) | (df["PAR_Curr"] > 28),
        "জরুরি মাঠ তদারকি ও বকেয়া আদায় ড্রাইভ",
        np.where(df["OTR_Curr"] < 92, "সাপ্তাহিক কিস্তি ফলোআপ ও সঞ্চয় পুশ", "স্বাভাবিক / ধরে রাখুন"),
    )
    return df


def style_diff(df: pd.DataFrame, cols: list[str], inverse_cols: set[str] | None = None):
    inverse_cols = inverse_cols or set()

    def clr_factory(col_name: str):
        inv = col_name in inverse_cols

        def clr(v):
            if pd.isna(v):
                return ""
            is_good = (v < 0) if inv else (v > 0)
            is_bad = (v > 0) if inv else (v < 0)
            if is_good:
                return "background-color: #dcfce7; color: #166534; font-weight: 600;"
            if is_bad:
                return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"
            return ""

        return clr

    existing = [c for c in cols if c in df.columns]
    styler = df.style
    for col in existing:
        styler = styler.map(clr_factory(col), subset=[col])
    return styler


def build_summary_comp(df: pd.DataFrame) -> pd.DataFrame:
    otr_curr_avg = df["OTR_Curr"].mean() if df["OTR_Curr"].notna().any() else np.nan
    par_curr_avg = df["PAR_Curr"].mean() if df["PAR_Curr"].notna().any() else np.nan

    rows = [
        ("Member", df["Member_Prev"].sum(min_count=1), df["Member_Curr"].sum(min_count=1)),
        ("Savings", df["Savings_Prev"].sum(min_count=1), df["Savings_Curr"].sum(min_count=1)),
        ("Loan Outstanding", df["Loan_Prev"].sum(min_count=1), df["Loan_Curr"].sum(min_count=1)),
        ("Total Due (Total)", df["Due_Prev_Total"].sum(min_count=1), df["Total_Due_Curr"].sum(min_count=1)),
        ("OTR Curr (Avg %)", DEFAULT_OTR_PREV, otr_curr_avg),
        ("PAR Curr (Avg %)", DEFAULT_PAR_PREV, par_curr_avg),
    ]
    out = []
    for metric, prev_v, curr_v in rows:
        diff_v = (curr_v - prev_v) if (pd.notna(prev_v) and pd.notna(curr_v)) else np.nan
        out.append({"Metric": metric, "Prev": prev_v, "Curr": curr_v, "Diff": diff_v})
    return pd.DataFrame(out)


def build_summary_from_comp(summary_comp: pd.DataFrame, scope_title: str) -> str:
    lookup = summary_comp.set_index("Metric")

    def val(metric, col):
        if metric in lookup.index and col in lookup.columns:
            return lookup.loc[metric, col]
        return np.nan

    otr_curr = val("OTR Curr (Avg %)", "Curr")
    otr_diff = val("OTR Curr (Avg %)", "Diff")
    par_curr = val("PAR Curr (Avg %)", "Curr")
    par_diff = val("PAR Curr (Avg %)", "Diff")
    due_prev = val("Total Due (Total)", "Prev")
    due_curr = val("Total Due (Total)", "Curr")
    due_diff = val("Total Due (Total)", "Diff")
    mem_diff = val("Member", "Diff")
    sav_diff = val("Savings", "Diff")
    loan_diff = val("Loan Outstanding", "Diff")

    otr_diff_str = f"{otr_diff:+.2f} pp" if pd.notna(otr_diff) else "-"
    par_diff_str = f"{par_diff:+.2f} pp" if pd.notna(par_diff) else "-"
    due_diff_str = f"{due_diff:+,.2f}" if pd.notna(due_diff) else "-"
    mem_diff_str = f"{mem_diff:+.0f}" if pd.notna(mem_diff) else "-"
    sav_diff_str = f"{sav_diff:+,.2f}" if pd.notna(sav_diff) else "-"
    loan_diff_str = f"{loan_diff:+,.2f}" if pd.notna(loan_diff) else "-"

    lines = [
        f"#### পরামর্শ ও করণীয় — **{scope_title}**",
        f"- **বর্তমান চিত্র:** OTR **{fmt2(otr_curr)}%** (Prev 100%: **{otr_diff_str}**), PAR **{fmt2(par_curr)}%** (Prev 0%: **{par_diff_str}**), Total Due **{fmt2(due_prev)} → {fmt2(due_curr)}** (**{due_diff_str}**)।",
        f"- **পূর্ববর্তী বনাম বর্তমান:** সদস্য **{mem_diff_str}**, সঞ্চয় **{sav_diff_str}**, ঋণস্থিতি **{loan_diff_str}**।",
    ]
    if pd.notna(otr_curr) and otr_curr < 85:
        lines.append("- **OTR উন্নতির করণীয়:** কিস্তি আদায় বেশ কম; কেন্দ্রভিত্তিক ২ দিন আগে রিমাইন্ডার এবং শাখা ব্যবস্থাপকের সাথে যৌথ মাঠ ভিজিট করুন।")
    elif pd.notna(otr_curr) and otr_curr < 92:
        lines.append("- **OTR উন্নতির করণীয়:** সাপ্তাহিক ওভারডিউ তালিকা আলাদা করে সকালের রুট প্ল্যানে রাখুন।")
    else:
        lines.append("- **OTR ধরে রাখার করণীয়:** ধারাবাহিক মাঠ ফলোআপ বজায় রাখুন এবং ওভারডিউ গ্রাহকদের আগাম সতর্ক করুন।")

    if pd.notna(par_curr) and par_curr > 28:
        lines.append("- **PAR ঝুঁকি নিয়ন্ত্রণ:** PAR উচ্চ পর্যায়ে আছে; বকেয়া সদস্যদের পুনঃতফসিল/আদায় ক্যাম্প এবং সাপ্তাহিক রিভিউ বাধ্যতামূলক করুন।")
    return "\n".join(lines)


def train_otr_predictor(df: pd.DataFrame):
    features = ["Member_Curr", "Savings_Curr", "Loan_Curr", "Total_Due_Curr", "PAR_Curr"]
    valid = df.dropna(subset=features + ["OTR_Curr"])
    if len(valid) < 8:
        return None
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestRegressor(n_estimators=120, random_state=42)),
    ])
    model.fit(valid[features], valid["OTR_Curr"])
    return model


# ---------------------------------------------------------------------------
# UI Flow
# ---------------------------------------------------------------------------
uploaded_files = st.file_uploader(
    "SDI রিপোর্ট আপলোড করুন (PDF, XLS, XLSX, HTML, CSV, ZIP)",
    type=["pdf", "xls", "xlsx", "html", "htm", "csv", "tsv", "zip"],
    accept_multiple_files=True,
)

with st.expander("✍️ ম্যানুয়ালি ডেটা টাইপ করে বসান (স্টাফ / শাখা)", expanded=False):
    use_manual_entry = st.checkbox(
        "ম্যানুয়াল এন্ট্রি ড্যাশবোর্ডে যুক্ত করুন (ফাইল না থাকলেও কাজ করবে)",
        value=False,
    )
    edited_manual_df = st.data_editor(
        MANUAL_STAFF_TEMPLATE,
        num_rows="dynamic",
        use_container_width=True,
        key="manual_staff_editor",
    )

all_frames = []
debug_logs = []

if uploaded_files:
    for uf in uploaded_files:
        for df_part, dbg in _extract_uploaded_frames(uf.getvalue(), uf.name):
            debug_logs.append(dbg)
            if df_part is not None and not df_part.empty:
                all_frames.append(df_part)

if use_manual_entry and edited_manual_df is not None and not edited_manual_df.empty:
    manual_clean = edited_manual_df.copy()
    manual_clean["Branch"] = manual_clean["Branch"].fillna("Manual Branch").astype(str).str.strip()
    manual_clean["Field Officer Name"] = manual_clean["Field Officer Name"].fillna("Manual Staff").astype(str).str.strip()
    manual_clean["Period"] = manual_clean.get("Period", "Manual Entry")
    manual_clean["OTR_Prev"] = pd.to_numeric(manual_clean.get("OTR_Prev", DEFAULT_OTR_PREV), errors="coerce").fillna(DEFAULT_OTR_PREV)
    manual_clean["PAR_Prev"] = pd.to_numeric(manual_clean.get("PAR_Prev", DEFAULT_PAR_PREV), errors="coerce").fillna(DEFAULT_PAR_PREV)
    all_frames.append(manual_clean)

with st.expander("পার্সিং ডায়াগনস্টিকস / লগ", expanded=False):
    if debug_logs:
        st.code("\n\n".join(debug_logs))
    else:
        st.info("কোনো ফাইল আপলোড করা হয়নি; নিচে ম্যানুয়াল/ডেমো তুলনা ব্যবহার করা হচ্ছে।")

if not all_frames:
    manual_rows = [
        {"Metric": k, "Prev": to_num(v[0]), "Curr": to_num(v[1])}
        for k, v in MANUAL_DEFAULTS.items()
    ]
    manual_df = pd.DataFrame(manual_rows)
    manual_df["Diff"] = manual_df["Curr"] - manual_df["Prev"]
    st.subheader("ম্যানুয়াল সারসংক্ষেপ তুলনা")
    st.dataframe(style_diff(manual_df, ["Diff"]), use_container_width=True)
    st.markdown(build_summary_from_comp(manual_df, "Manual Default Branch"))
    st.stop()

data_df = enrich_metrics(pd.concat(all_frames, ignore_index=True))

branches = ["All Branches"] + sorted(data_df["Branch"].dropna().unique().tolist())
selected_branch = st.selectbox("শাখা নির্বাচন করুন", branches)

filtered = data_df if selected_branch == "All Branches" else data_df[data_df["Branch"] == selected_branch].copy()
if filtered.empty:
    st.warning("নির্বাচিত শাখার জন্য কোনো ডেটা পাওয়া যায়নি।")
    st.stop()

summary_comp = build_summary_comp(filtered)
st.subheader(f"সারসংক্ষেপ তুলনা — {selected_branch}")
st.dataframe(style_diff(summary_comp, ["Diff"]), use_container_width=True)
st.markdown(build_summary_from_comp(summary_comp, selected_branch))

st.subheader("স্টাফ / ফিল্ড অফিসারভিত্তিক বিস্তারিত")
display_cols = [
    "Branch", "Borrower_No", "Loan_No", "Field Officer Name",
    "Member_Prev", "Member_Curr", "Member_Diff",
    "Savings_Prev", "Savings_Curr", "Savings_Diff", "Savings_Growth_%",
    "Loan_Prev", "Loan_Curr", "Loan_Diff",
    "Due_Prev_Total", "Total_Due_Curr", "Due_Diff",
    "OTR_Prev", "OTR_Curr", "OTR_Diff", "OTR_Gap_pp",
    "PAR_Prev", "PAR_Curr", "PAR_Diff", "Action_Plan",
]
existing_display_cols = [c for c in display_cols if c in filtered.columns]
styled_staff = style_diff(
    filtered[existing_display_cols],
    ["Member_Diff", "Savings_Diff", "Savings_Growth_%", "Loan_Diff", "Due_Diff", "OTR_Diff", "OTR_Gap_pp", "PAR_Diff"],
    inverse_cols={"Due_Diff", "PAR_Diff"},
)
st.dataframe(styled_staff, use_container_width=True)

predictor = train_otr_predictor(data_df)
if predictor is not None:
    feat_cols = ["Member_Curr", "Savings_Curr", "Loan_Curr", "Total_Due_Curr", "PAR_Curr"]
    pred_df = filtered.dropna(subset=feat_cols).copy()
    if not pred_df.empty:
        pred_df["Predicted_OTR"] = predictor.predict(pred_df[feat_cols]).round(2)
        st.subheader("ML সম্ভাব্য OTR পূর্বাভাস")
        st.dataframe(
            pred_df[["Branch", "Field Officer Name", "OTR_Curr", "Predicted_OTR", "PAR_Curr", "Action_Plan"]],
            use_container_width=True,
        )

csv_buf = io.StringIO()
filtered[existing_display_cols].to_csv(csv_buf, index=False)
st.download_button(
    "📥 ফিল্টার করা রিপোর্ট (CSV) ডাউনলোড করুন",
    data=csv_buf.getvalue().encode("utf-8-sig"),
    file_name=f"sdi_mom_report_{selected_branch.replace(' ', '_')}.csv",
    mime="text/csv",
)
