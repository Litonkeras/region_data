import io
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
    "Member Balance": ("476", "484"),
    "Savings Balance": ("4005185", "4114722"),
    "Loan Outstanding": ("20629769.37", "20641123.35"),
    "OTR": (str(DEFAULT_OTR_PREV), "76.41"),
    "PAR": (str(DEFAULT_PAR_PREV), "37.34"),
}

CORE_COLUMN_ALIASES = {
    "Borrower_No": ["borrowerno", "borrowerid", "memberid", "clientid", "borrower", "pin", "mbrid"],
    "Loan_No": ["loanno", "loanid", "accountno", "loanac", "loanaccount", "disbursementno"],
    "Member_Balance": ["memberbalance", "membercurr", "currmember", "member", "activemember", "memberprev", "prevmember"],
    "Savings_Balance": ["savingsbalance", "savingscurr", "currsavings", "savings", "savingsprev", "prevsavings"],
    "Loan_Outstanding": ["loanoutstanding", "loancurr", "outstanding", "loan", "principaloutstanding", "loanprev", "prevloan"],
    "OTR_Curr": ["otr", "otrcurr", "otrpercent", "ontimerecovery"],
    "PAR_Curr": ["par", "parcurr", "parpercent", "portfolioatrisk"],
}

DUE_COLUMN_ALIASES = {
    "Due_Prev": ["dueprev", "previousdue", "totaldueprevious", "prevdue", "overdueprev"],
    "Due_Curr": ["duecurr", "currentdue", "totalduecurrent", "totaldue", "dueamount", "overdue", "due"],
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

    def _ensure_cell(self, r_idx: int, c_idx: int):
        while len(self._grid) <= r_idx:
            self._grid.append([])
        while len(self._grid[r_idx]) <= c_idx:
            self._grid[r_idx].append("")

    def _place_cell(self, row_idx: int, text: str, colspan: int, rowspan: int):
        self._ensure_cell(row_idx, 0)
        row = self._grid[row_idx]
        col_idx = 0
        guard = 0
        while guard < 500:
            guard += 1
            self._ensure_cell(row_idx, col_idx)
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
                self._ensure_cell(target_r, target_c)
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
            self._ensure_cell(self._row_idx, 0)
        elif self._in_row and t in ("td", "th"):
            self._in_cell = True
            self._cell_buf = []
            try:
                self._cell_colspan = max(1, min(50, int(str(attr_map.get("colspan", "1")).strip())))
            except ValueError:
                self._cell_colspan = 1
            try:
                self._cell_rowspan = max(1, min(50, int(str(attr_map.get("rowspan", "1")).strip())))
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
                self._ensure_cell(r_i, c_i)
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
    parser.close()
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


def to_num(val) -> float:
    if _is_missing_scalar(val):
        return np.nan
    s = str(val).strip()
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
    for cand in cands:
        k = re.sub(r"[^a-z0-9]", "", str(cand).lower())
        if not k:
            continue
        for norm_k, orig in norm.items():
            if k in norm_k:
                return orig
    return None


def find_col_by_aliases(cols, aliases: list[str]):
    return find_col(cols, aliases)


def _find_header_row_idx(raw_df: pd.DataFrame) -> int:
    targets = (
        {t for aliases in CORE_COLUMN_ALIASES.values() for t in aliases}
        | {t for aliases in DUE_COLUMN_ALIASES.values() for t in aliases}
        | {"name", "officer", "staff", "branch"}
    )
    best_idx, best_score = 0, -1
    for i in range(min(12, len(raw_df))):
        cells = [
            re.sub(r"[^a-z0-9]", "", str(x).lower())
            for x in raw_df.iloc[i].tolist()
            if not _is_missing_scalar(x) and pd.notna(x)
        ]
        score = sum(
            1
            for c in cells
            if c in targets or any(t in c for t in ("otr", "par", "loan", "member", "savings", "borrower", "due"))
        )
        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx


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


def extract_core_and_due_frames(raw_df: pd.DataFrame, branch_label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if raw_df is None or raw_df.shape[0] < 2:
        return pd.DataFrame(), pd.DataFrame()

    header_idx = _find_header_row_idx(raw_df)
    raw_headers = raw_df.iloc[header_idx].tolist()
    headers: list[str] = []
    seen: dict[str, int] = {}
    for i, x in enumerate(raw_headers):
        base = (
            f"col_{i}"
            if _is_missing_scalar(x) or pd.isna(x) or not str(x).strip()
            else re.sub(r"\s+", " ", str(x).strip())
        )
        cnt = seen.get(base, 0)
        seen[base] = cnt + 1
        headers.append(base if cnt == 0 else f"{base}_{cnt}")

    df = raw_df.iloc[header_idx + 1 :].copy()
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    df.columns = headers
    df = df.reset_index(drop=True)
    n_rows = len(df)
    fallback_branch = str(branch_label)

    def clean_text(aliases, default: str = "") -> pd.Series:
        col = find_col_by_aliases(df.columns, aliases)
        if col is None:
            return pd.Series([default] * n_rows, index=range(n_rows), dtype="object")
        s = df[col]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        vals = [
            default
            if (_is_missing_scalar(x) or pd.isna(x) or not str(x).strip())
            else re.sub(r"\.0$", "", str(x).strip())
            for x in s.tolist()
        ]
        return pd.Series(vals, index=range(n_rows), dtype="object")

    def clean_num(aliases) -> pd.Series:
        col = find_col_by_aliases(df.columns, aliases)
        if col is None:
            return pd.Series(np.nan, index=range(n_rows), dtype="float64")
        s = df[col]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        vals = [to_num(x) for x in s.tolist()]
        return pd.to_numeric(pd.Series(vals, index=range(n_rows)), errors="coerce").astype("float64")

    branch_series = clean_text(["branchname", "branch"], default=fallback_branch)
    officer_series = clean_text(["fieldofficername", "officername", "staffname", "fo", "name"], default="Unknown")
    borrower_series = clean_text(CORE_COLUMN_ALIASES["Borrower_No"], default="")
    loan_no_series = clean_text(CORE_COLUMN_ALIASES["Loan_No"], default="")

    member_bal = clean_num(CORE_COLUMN_ALIASES["Member_Balance"])
    savings_bal = clean_num(CORE_COLUMN_ALIASES["Savings_Balance"])
    loan_out = clean_num(CORE_COLUMN_ALIASES["Loan_Outstanding"])

    otr_curr = clean_num(CORE_COLUMN_ALIASES["OTR_Curr"])
    par_curr = clean_num(CORE_COLUMN_ALIASES["PAR_Curr"])
    otr_prev = pd.Series([DEFAULT_OTR_PREV] * n_rows, index=range(n_rows), dtype="float64")
    par_prev = pd.Series([DEFAULT_PAR_PREV] * n_rows, index=range(n_rows), dtype="float64")

    due_prev = clean_num(DUE_COLUMN_ALIASES["Due_Prev"])
    due_curr = clean_num(DUE_COLUMN_ALIASES["Due_Curr"])

    core_df = pd.DataFrame({
        "Branch": branch_series,
        "Field Officer": officer_series,
        "Borrower No": borrower_series,
        "Loan No": loan_no_series,
        "Member Balance": member_bal,
        "Savings Balance": savings_bal,
        "Loan Outstanding": loan_out,
        "OTR Prev": otr_prev,
        "OTR Curr": otr_curr,
        "OTR Diff": (otr_curr - otr_prev).round(2),
        "PAR Prev": par_prev,
        "PAR Curr": par_curr,
        "PAR Diff": (par_curr - par_prev).round(2),
    })

    due_df = pd.DataFrame({
        "Branch": branch_series.copy(),
        "Field Officer": officer_series.copy(),
        "Borrower No": borrower_series.copy(),
        "Loan No": loan_no_series.copy(),
        "Due Prev": due_prev,
        "Due Curr": due_curr,
    })
    due_df["Due Diff"] = (due_df["Due Curr"] - due_df["Due Prev"]).round(2)

    core_keep = (
        core_df[["Member Balance", "Savings Balance", "Loan Outstanding", "OTR Curr", "PAR Curr"]].notna().any(axis=1)
        | (core_df["Loan No"] != "")
        | (core_df["Borrower No"] != "")
    )
    due_keep = due_df[["Due Prev", "Due Curr"]].notna().any(axis=1)

    return core_df.loc[core_keep].reset_index(drop=True), due_df.loc[due_keep].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def parse_sdi_pdf_cached(file_bytes: bytes, file_name: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        pages = pdf.pages
        text = "\n".join(p.extract_text(layout=True) or p.extract_text() or "" for p in pages)
        if not text.strip():
            return pd.DataFrame(), pd.DataFrame(), "PDF-এ কোনো টেক্সট পাওয়া যায়নি (সম্ভবত স্ক্যান/ইমেজ PDF)।"

        m_branch = re.search(r"Branch\s*(?:Name\s*&?\s*Code)?\s*[:\-]\s*(.+)", text, flags=re.I)
        branch_name = m_branch.group(1).splitlines()[0].strip() if m_branch else file_name.rsplit(".", 1)[0]

        table_frames = []
        for page in pages:
            for tb in page.extract_tables() or []:
                cleaned = [
                    [re.sub(r"\s+", " ", str(c or "")).strip() for c in r]
                    for r in tb
                    if any(str(c or "").strip() for c in r)
                ]
                if len(cleaned) >= 2:
                    table_frames.append(pd.DataFrame(cleaned))

        core_parts, due_parts = [], []
        for raw_tb in table_frames:
            c_df, d_df = extract_core_and_due_frames(raw_tb, branch_name)
            if not c_df.empty:
                core_parts.append(c_df)
            if not d_df.empty:
                due_parts.append(d_df)

        core_out = pd.concat(core_parts, ignore_index=True) if core_parts else pd.DataFrame()
        due_out = pd.concat(due_parts, ignore_index=True) if due_parts else pd.DataFrame()
        debug_info = f"PDF Pages={len(pages)} | CoreRows={len(core_out)} | DueRows={len(due_out)}"
        return core_out, due_out, debug_info


@st.cache_data(show_spinner=False)
def parse_tabular_cached(file_bytes: bytes, file_name: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    sheets, notes = _read_any_tabular_sheets(file_bytes, file_name)
    if not sheets:
        return pd.DataFrame(), pd.DataFrame(), "Sheet/Table read failed\n" + "\n".join(notes)

    core_parts, due_parts = [], []
    for label, raw_df in sheets:
        c_df, d_df = extract_core_and_due_frames(raw_df, label)
        if not c_df.empty:
            core_parts.append(c_df)
        if not d_df.empty:
            due_parts.append(d_df)

    core_out = pd.concat(core_parts, ignore_index=True) if core_parts else pd.DataFrame()
    due_out = pd.concat(due_parts, ignore_index=True) if due_parts else pd.DataFrame()
    info = f"Sheets={[s[0] for s in sheets]} | CoreRows={len(core_out)} | DueRows={len(due_out)}"
    return core_out, due_out, info


def _extract_uploaded_frames(file_bytes: bytes, file_name: str) -> list[tuple[pd.DataFrame, pd.DataFrame, str]]:
    if file_name.lower().endswith(".zip") and zipfile.is_zipfile(io.BytesIO(file_bytes)):
        out = []
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
            for member in zf.namelist():
                if member.endswith("/"):
                    continue
                m_bytes = zf.read(member)
                if member.lower().endswith(".pdf") or m_bytes.startswith(b"%PDF-"):
                    c_df, d_df, dbg = parse_sdi_pdf_cached(m_bytes, member)
                else:
                    c_df, d_df, dbg = parse_tabular_cached(m_bytes, member)
                out.append((c_df, d_df, f"{file_name} -> {member}: {dbg}"))
        return out

    if file_bytes.startswith(b"%PDF-") or file_name.lower().endswith(".pdf"):
        c_df, d_df, dbg = parse_sdi_pdf_cached(file_bytes, file_name)
        return [(c_df, d_df, dbg)]

    c_df, d_df, dbg = parse_tabular_cached(file_bytes, file_name)
    return [(c_df, d_df, dbg)]


# ---------------------------------------------------------------------------
# Styling & Summary
# ---------------------------------------------------------------------------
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

    styler = df.style
    for col in [c for c in cols if c in df.columns]:
        styler = styler.map(clr_factory(col), subset=[col])
    return styler


def build_core_summary(core_df: pd.DataFrame, scope_title: str) -> str:
    if core_df is None or core_df.empty:
        return f"#### সারসংক্ষেপ — **{scope_title}**\n- কোনো তথ্য পাওয়া যায়নি।"

    def num_series(col: str) -> pd.Series:
        if col not in core_df.columns:
            return pd.Series(np.nan, index=core_df.index, dtype="float64")
        return pd.to_numeric(core_df[col], errors="coerce")

    if "Borrower No" in core_df.columns:
        unique_borrowers = core_df["Borrower No"].astype(str).str.strip().replace("", np.nan).nunique()
    else:
        unique_borrowers = np.nan

    member_series = num_series("Member Balance")
    member_val = (
        float(unique_borrowers)
        if pd.notna(unique_borrowers) and unique_borrowers > 0
        else member_series.sum(min_count=1)
    )
    sav_val = num_series("Savings Balance").sum(min_count=1)
    loan_val = num_series("Loan Outstanding").sum(min_count=1)

    otr_series = num_series("OTR Curr")
    par_series = num_series("PAR Curr")

    otr_avg = otr_series.mean() if otr_series.notna().any() else np.nan
    par_avg = par_series.mean() if par_series.notna().any() else np.nan

    otr_diff_avg = (otr_avg - DEFAULT_OTR_PREV) if pd.notna(otr_avg) else np.nan
    par_diff_avg = (par_avg - DEFAULT_PAR_PREV) if pd.notna(par_avg) else np.nan

    otr_diff_str = f"{otr_diff_avg:+.2f} pp" if pd.notna(otr_diff_avg) else "-"
    par_diff_str = f"{par_diff_avg:+.2f} pp" if pd.notna(par_diff_avg) else "-"

    lines = [
        f"#### সারসংক্ষেপ — **{scope_title}**",
        f"- **সদস্য (Unique Borrower / Balance):** **{fmt2(member_val)}**, **সঞ্চয় স্থিতি:** **{fmt2(sav_val)}**, **ঋণস্থিতি:** **{fmt2(loan_val)}**।",
        f"- **OTR (Prev {DEFAULT_OTR_PREV:.0f}% → Curr):** **{fmt2(otr_avg)}%** (**{otr_diff_str}**), **PAR (Prev {DEFAULT_PAR_PREV:.0f}% → Curr):** **{fmt2(par_avg)}%** (**{par_diff_str}**)।",
    ]
    if pd.notna(otr_avg) and otr_avg < 85:
        lines.append("- **করণীয়:** OTR কম; কেন্দ্রভিত্তিক আগাম ফলোআপ ও যৌথ মাঠ তদারকি জোরদার করুন।")
    if pd.notna(par_avg) and par_avg > 28:
        lines.append("- **ঝুঁকি সতর্কতা:** PAR উচ্চ পর্যায়ে আছে; বকেয়া হিসাবগুলো আলাদা ট্যাবে যাচাই করুন।")
    return "\n".join(lines)


def train_otr_predictor(df: pd.DataFrame):
    features = ["Member Balance", "Savings Balance", "Loan Outstanding", "PAR Curr"]
    if not set(features + ["OTR Curr"]).issubset(df.columns):
        return None
    valid = df.dropna(subset=features + ["OTR Curr"])
    if len(valid) < 8:
        return None
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestRegressor(n_estimators=120, random_state=42)),
    ])
    model.fit(valid[features], valid["OTR Curr"])
    return model


# ---------------------------------------------------------------------------
# UI Flow
# ---------------------------------------------------------------------------
uploaded_files = st.file_uploader(
    "SDI রিপোর্ট আপলোড করুন (PDF, XLS, XLSX, HTML, CSV, ZIP)",
    type=["pdf", "xls", "xlsx", "html", "htm", "csv", "tsv", "zip"],
    accept_multiple_files=True,
)

core_frames, due_frames, debug_logs = [], [], []

if uploaded_files:
    for uf in uploaded_files:
        for c_df, d_df, dbg in _extract_uploaded_frames(uf.getvalue(), uf.name):
            debug_logs.append(dbg)
            if c_df is not None and not c_df.empty:
                core_frames.append(c_df)
            if d_df is not None and not d_df.empty:
                due_frames.append(d_df)

with st.expander("পার্সিং ডায়াগনস্টিকস / লগ", expanded=False):
    if debug_logs:
        st.code("\n".join(debug_logs))
    else:
        st.info("কোনো ফাইল আপলোড করা হয়নি; নিচে ম্যানুয়াল ডিফল্ট দেখানো হচ্ছে।")

if not core_frames:
    manual_rows = [
        {"Metric": k, "Prev": to_num(v[0]), "Curr": to_num(v[1])}
        for k, v in MANUAL_DEFAULTS.items()
    ]
    manual_df = pd.DataFrame(manual_rows)
    manual_df["Diff"] = manual_df["Curr"] - manual_df["Prev"]
    st.subheader("ম্যানুয়াল সারসংক্ষেপ")
    st.dataframe(style_diff(manual_df, ["Diff"]), use_container_width=True)
    st.stop()

core_combined = pd.concat(core_frames, ignore_index=True)
due_combined = pd.concat(due_frames, ignore_index=True) if due_frames else pd.DataFrame()

branches = ["All Branches"] + sorted(core_combined["Branch"].dropna().unique().tolist())
selected_branch = st.selectbox("শাখা নির্বাচন করুন", branches)

core_view = core_combined if selected_branch == "All Branches" else core_combined[core_combined["Branch"] == selected_branch].copy()
due_view = (
    pd.DataFrame()
    if due_combined.empty
    else (due_combined if selected_branch == "All Branches" else due_combined[due_combined["Branch"] == selected_branch].copy())
)

if core_view.empty:
    st.warning("নির্বাচিত শাখার জন্য কোনো ডেটা পাওয়া যায়নি।")
    st.stop()

st.markdown(build_core_summary(core_view, selected_branch))

tab_core, tab_due = st.tabs([
    "📋 মূল পোর্টফোলিও (Member / Savings / Loan / OTR / PAR)",
    "⏳ আলাদা বকেয়া (Due)",
])

with tab_core:
    st.dataframe(
        style_diff(core_view, ["OTR Diff", "PAR Diff"], inverse_cols={"PAR Diff"}),
        use_container_width=True,
    )

    predictor = train_otr_predictor(core_combined)
    feat_cols = ["Member Balance", "Savings Balance", "Loan Outstanding", "PAR Curr"]
    if predictor is not None:
        pred_df = core_view.dropna(subset=feat_cols).copy()
        if not pred_df.empty:
            pred_df["Predicted OTR"] = predictor.predict(pred_df[feat_cols]).round(2)
            st.subheader("ML সম্ভাব্য OTR পূর্বাভাস")
            cols_to_show = [c for c in ["Branch", "Field Officer", "Borrower No", "Loan No", "OTR Curr", "Predicted OTR", "PAR Curr"] if c in pred_df.columns]
            st.dataframe(pred_df[cols_to_show], use_container_width=True)

with tab_due:
    if not due_view.empty:
        st.dataframe(style_diff(due_view, ["Due Diff"], inverse_cols={"Due Diff"}), use_container_width=True)
    else:
        st.info("এই ফাইলে আলাদা বকেয়া (Due) কলাম পাওয়া যায়নি।")

excel_buf = io.BytesIO()
with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
    core_view.to_excel(writer, sheet_name="Core_Portfolio", index=False)
    if not due_view.empty:
        due_view.to_excel(writer, sheet_name="Due_Section", index=False)

st.download_button(
    "📥 রিপোর্ট ডাউনলোড করুন (Excel - 2 Sheets)",
    data=excel_buf.getvalue(),
    file_name=f"sdi_report_{selected_branch.replace(' ', '_')}.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
