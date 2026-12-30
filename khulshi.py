import io
import os
import re
import numpy as np
import pandas as pd
import streamlit as st
from lxml import html as lh
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Khulshi Periodical Progress Dashboard", layout="wide")

BRANCH_OPTIONS = [
    "Shantir Hat (120)",
    "Agrabad Branch",
    "Khulshi Branch",
    "Pahartali Branch",
    "Halishahar Branch",
    "Bahaddarhat Branch",
]

NUMERIC_COLS = [
    "Member_Prev", "Member_Curr",
    "Borrower_Prev", "Borrower_Curr",
    "Savings_Prev", "Savings_Curr",
    "Loan_Prev", "Loan_Curr",
    "Due_Prev", "Due_Curr",
    "OTR_Prev", "OTR_Curr",
    "PAR_Prev", "PAR_Curr",
]

REQUIRED_COLS = ["FO_Code", "FO_Name"] + NUMERIC_COLS


def make_empty_df(rows: int = 3) -> pd.DataFrame:
    data = []
    for _ in range(rows):
        row = {"FO_Code": "", "FO_Name": ""}
        for col in NUMERIC_COLS:
            row[col] = np.nan
        data.append(row)
    return pd.DataFrame(data, columns=REQUIRED_COLS)


def clean_num(val) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.00
    s = re.sub(r"[^\d.\-]", "", str(val).strip())
    try:
        return round(float(s), 2) if s not in ("", "-", ".", "-.") else 0.00
    except ValueError:
        return 0.00


def is_html_content(raw: bytes) -> bool:
    sample = raw[:4096].lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    return any(tok in sample for tok in (b"<html", b"<!doctype", b"<table", b"<div", b"<tr"))


def cells_to_record(cells: list[str]) -> dict | None:
    cells = [re.sub(r"\s+", " ", str(c or "")).strip() for c in cells]
    if len(cells) < 10 or not re.fullmatch(r"\d+", cells[0]):
        return None
    if len(cells) >= 28:
        due_prev = clean_num(cells[22]) if len(cells) > 22 else 0.00
        due_curr = clean_num(cells[26]) if len(cells) > 26 else 0.00
        return {
            "FO_Code": cells[1],
            "FO_Name": cells[2],
            "Member_Prev": clean_num(cells[3]),
            "Member_Curr": clean_num(cells[4]),
            "Savings_Prev": clean_num(cells[7]),
            "Savings_Curr": clean_num(cells[8]),
            "Loan_Prev": clean_num(cells[9]),
            "Loan_Curr": clean_num(cells[10]),
            "Borrower_Prev": clean_num(cells[14]),
            "Borrower_Curr": clean_num(cells[15]),
            "Due_Prev": due_prev,
            "Due_Curr": due_curr,
            "OTR_Prev": 100.00,
            "OTR_Curr": clean_num(cells[27]),
            "PAR_Prev": 0.00,
            "PAR_Curr": clean_num(cells[28]) if len(cells) > 28 else 0.00,
        }
    return None


def parse_html_xls(raw: bytes) -> tuple[pd.DataFrame, dict]:
    text = raw.decode("utf-8", errors="replace")
    doc = lh.fromstring(text)
    full_text = re.sub(r"\s+", " ", " ".join(doc.xpath("//text()"))).strip()

    meta = {"format": "HTML-XLS", "branch": None, "reporting_date": None, "print_date": None}
    m_br = re.search(r"Branch Name\s*&\s*Code\s*:?\s*(.+?)(?=\s+Branch Address|\s+Reporting Date|$)", full_text, re.I)
    if m_br:
        meta["branch"] = m_br.group(1).strip()
    m_rep = re.search(r"Reporting Date\s*:?\s*([0-9\-]+\s+To\s+[0-9\-]+)", full_text, re.I)
    if m_rep:
        meta["reporting_date"] = m_rep.group(1).strip()
    m_pr = re.search(r"Print Date\s*:?\s*([0-9\-]+)", full_text, re.I)
    if m_pr:
        meta["print_date"] = m_pr.group(1).strip()

    records = []
    for tr in doc.xpath("//table//tr"):
        cells = [re.sub(r"\s+", " ", td.text_content()).strip() for td in tr.xpath("./th|./td")]
        rec = cells_to_record(cells)
        if rec:
            records.append(rec)
    return pd.DataFrame(records), meta


def map_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {str(c).strip().lower(): c for c in df.columns if c is not None}

    def pick(candidates, default=0.00, is_str=False):
        for cand in candidates:
            if cand.lower() in col_map:
                return df[col_map[cand.lower()]]
        return pd.Series(["" if is_str else default] * len(df))

    return pd.DataFrame({
        "FO_Code": pick(["fo_code", "field officer code", "code"], "", True).astype(str),
        "FO_Name": pick(["fo_name", "field officer name", "staff", "name"], "", True).astype(str),
        "Member_Prev": pick(["member_prev", "member prev", "prev member"]).map(clean_num),
        "Member_Curr": pick(["member_curr", "member curr", "member balance"]).map(clean_num),
        "Borrower_Prev": pick(["borrower_prev", "borrower prev", "prev borrower"]).map(clean_num),
        "Borrower_Curr": pick(["borrower_curr", "borrower curr", "borrower no"]).map(clean_num),
        "Savings_Prev": pick(["savings_prev", "savings prev", "savings balance"]).map(clean_num),
        "Savings_Curr": pick(["savings_curr", "savings curr"]).map(clean_num),
        "Loan_Prev": pick(["loan_prev", "loan prev", "loan outstanding"]).map(clean_num),
        "Loan_Curr": pick(["loan_curr", "loan curr"]).map(clean_num),
        "Due_Prev": pick(["due_prev", "total due previous", "বকেয়া পূর্ব"]).map(clean_num),
        "Due_Curr": pick(["due_curr", "total due current", "বকেয়া বর্তমান"]).map(clean_num),
        "OTR_Prev": pick(["otr_prev", "prev otr"], 100.00).map(clean_num),
        "OTR_Curr": pick(["otr_curr", "otr", "curr otr"]).map(clean_num),
        "PAR_Prev": pick(["par_prev", "prev par"], 0.00).map(clean_num),
        "PAR_Curr": pick(["par_curr", "par", "curr par"]).map(clean_num),
    })


def extract_positional_from_raw_sheet(raw_df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, row in raw_df.iterrows():
        cells = ["" if pd.isna(v) else str(v).strip() for v in row.tolist()]
        rec = cells_to_record(cells)
        if rec:
            records.append(rec)
    return pd.DataFrame(records)


def parse_uploaded_file(uploaded_file) -> tuple[pd.DataFrame, dict]:
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    meta = {"file_name": uploaded_file.name, "size_kb": round(len(raw) / 1024, 2), "format": name.split(".")[-1].upper()}

    if name.endswith((".html", ".htm")) or (name.endswith(".xls") and is_html_content(raw)):
        df, h_meta = parse_html_xls(raw)
        meta.update(h_meta)
        if not df.empty:
            return df, meta
        raise ValueError("HTML/XLS ফাইলে ফিল্ড অফিসারের সারি পাওয়া যায়নি।")

    if name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw))
        meta["sheets"] = ["CSV"]
        mapped = map_dataframe_columns(df)
        if not mapped.empty:
            return mapped, meta
        raise ValueError("CSV ফাইলে ডেটা পাওয়া যায়নি।")

    if name.endswith((".xlsx", ".xls")):
        engine = "openpyxl" if name.endswith(".xlsx") else "xlrd"
        xls = pd.ExcelFile(io.BytesIO(raw), engine=engine)
        meta["sheets"] = xls.sheet_names
        for sheet in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet)
            mapped = map_dataframe_columns(df)
            has_named = any(
                k in [str(c).strip().lower() for c in df.columns]
                for k in ("fo_name", "field officer name", "member_curr", "savings_curr", "loan_curr")
            )
            if has_named and not mapped.empty:
                meta["active_sheet"] = sheet
                return mapped, meta

            raw_sheet = pd.read_excel(xls, sheet_name=sheet, header=None)
            pos_df = extract_positional_from_raw_sheet(raw_sheet)
            if not pos_df.empty:
                meta["active_sheet"] = sheet
                return pos_df, meta

        first_df = pd.read_excel(xls, sheet_name=xls.sheet_names[0])
        if not first_df.empty:
            meta["active_sheet"] = xls.sheet_names[0]
            return map_dataframe_columns(first_df), meta
        raise ValueError("Excel শিটে মানানসই ডেটা কলাম পাওয়া যায়নি।")

    if name.endswith(".pdf"):
        import pdfplumber
        records = []
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            meta["pages"] = len(pdf.pages)
            for page in pdf.pages:
                for tbl in page.extract_tables() or []:
                    for row in tbl:
                        rec = cells_to_record(row or [])
                        if rec:
                            records.append(rec)
        if records:
            return pd.DataFrame(records), meta
        raise ValueError("PDF টেবিল থেকে ফিল্ড অফিসারের সারি পড়া যায়নি।")

    raise ValueError("অসমর্থিত ফাইল ফরম্যাট।")


def sanitize_df(df: pd.DataFrame, preserve_nan: bool = False) -> pd.DataFrame:
    if df is None or df.empty:
        return make_empty_df(3)
    d = df.copy()
    for col in REQUIRED_COLS:
        if col not in d.columns:
            d[col] = "" if col in ("FO_Code", "FO_Name") else np.nan
    d = d[REQUIRED_COLS].copy()
    d["FO_Code"] = d["FO_Code"].fillna("").astype(str)
    d["FO_Name"] = d["FO_Name"].fillna("").astype(str)
    for col in NUMERIC_COLS:
        s = pd.to_numeric(d[col], errors="coerce")
        d[col] = s if preserve_nan else s.fillna(0.00).round(2)
    return d.reset_index(drop=True)


def compute_comparison(df: pd.DataFrame) -> pd.DataFrame:
    d = sanitize_df(df, preserve_nan=False)
    for metric in ["Member", "Borrower", "Savings", "Loan", "Due"]:
        prev = d[f"{metric}_Prev"]
        curr = d[f"{metric}_Curr"]
        d[f"{metric}_Diff"] = (curr - prev).round(2)
        d[f"{metric}_Ach_%"] = np.round(np.where(prev != 0, (curr / prev) * 100.0, np.nan), 2)
    d["OTR_Diff"] = (d["OTR_Curr"] - d["OTR_Prev"]).round(2)
    d["PAR_Diff"] = (d["PAR_Curr"] - d["PAR_Prev"]).round(2)
    return d


def run_ml_suite(comp: pd.DataFrame) -> pd.DataFrame:
    res = comp[["FO_Code", "FO_Name", "OTR_Curr", "PAR_Curr", "Due_Curr", "Loan_Diff", "Savings_Diff"]].copy()
    n = len(res)
    if n >= 2 and float(comp[NUMERIC_COLS].to_numpy().sum()) != 0.0:
        feats = res[["OTR_Curr", "PAR_Curr", "Due_Curr", "Loan_Diff", "Savings_Diff"]].values
        X_scaled = StandardScaler().fit_transform(feats)

        iso = IsolationForest(contamination="auto", random_state=42)
        iso_flag = iso.fit_predict(X_scaled)

        lof = LocalOutlierFactor(n_neighbors=min(n - 1, 5))
        lof_flag = lof.fit_predict(X_scaled)

        risk_votes = (iso_flag == -1).astype(int) + (lof_flag == -1).astype(int)
        res["Anomaly_Status"] = np.where(risk_votes >= 1, "ঝুঁকিপূর্ণ/ব্যতিক্রম", "স্বাভাবিক")

        km = KMeans(n_clusters=min(3, n), n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        res["Cluster_Group"] = [f"Group-{i + 1}" for i in labels]

        model = Ridge(alpha=1.0)
        y_target = np.clip(res["OTR_Curr"].values - 0.15 * res["PAR_Curr"].values + 3.0, 0, 100)
        model.fit(X_scaled, y_target)
        res["Projected_Next_OTR"] = np.clip(model.predict(X_scaled), 0, 100).round(2)
    else:
        res["Anomaly_Status"] = "ডেটা নেই"
        res["Cluster_Group"] = "-"
        res["Projected_Next_OTR"] = 0.00
    return res


def generate_llm_advice(branch_name: str, comp: pd.DataFrame, ml_df: pd.DataFrame) -> str:
    if float(comp[NUMERIC_COLS].to_numpy().sum()) == 0.0:
        return "কোনো ফাইল আপলোড করা হয়নি বা সব সেল ফাঁকা আছে। ডেটা আপলোড করুন অথবা ম্যানুয়ালি টাইপ করুন।"

    lines = [
        f"- {r['FO_Name']} ({r['FO_Code']}): Mem {r['Member_Diff']:+.2f} ({r['Member_Ach_%']:.2f}%), "
        f"Due {r['Due_Diff']:+.2f} ({r['Due_Ach_%']:.2f}%), OTR {r['OTR_Curr']:.2f} vs {r['OTR_Prev']:.2f}, "
        f"PAR {r['PAR_Curr']:.2f} vs {r['PAR_Prev']:.2f}"
        for _, r in comp.iterrows()
    ]
    prompt_text = "\n".join(lines)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "আপনি একজন মাইক্রোক্রেডিট রিজিওনাল ম্যানেজার অ্যাসিস্ট্যান্ট। বাংলায় সংক্ষিপ্ত করণীয় দিন।"},
                    {"role": "user", "content": f"ব্রাঞ্চ: {branch_name}\n{prompt_text}\nভবিষ্যতে কী করণীয় তা লিখুন।"},
                ],
                temperature=0.3,
            )
            return resp.choices[0].message.content
        except Exception as e:
            prefix = f"(LLM কল ব্যর্থ: {e} — অটো-পরামর্শ দেখানো হলো)\n\n"
    else:
        prefix = "(OPENAI_API_KEY সেট নেই — ML + রুল পরামর্শ দেখানো হলো)\n\n"

    out = [prefix]
    for _, r in comp.iterrows():
        status = ml_df.loc[ml_df["FO_Code"] == r["FO_Code"], "Anomaly_Status"].values[0]
        if r["PAR_Curr"] >= 10 or r["OTR_Diff"] < -10 or status != "স্বাভাবিক":
            out.append(
                f"* **{r['FO_Name']}**: OTR ব্যবধান `{r['OTR_Diff']:+.2f}`, PAR `{r['PAR_Curr']:.2f}%`, বকেয়া পরিবর্তন `{r['Due_Diff']:+.2f}` — "
                f"ওভারডিউ ভিজিট, কিস্তি আদায় ও ক্লাস্টার-ভিত্তিক মনিটরিং জোরদার করুন।"
            )
        elif r["Due_Diff"] > 0:
            out.append(
                f"* **{r['FO_Name']}**: বকেয়া বেড়েছে `{r['Due_Diff']:+.2f}` — বকেয়া কমানোর সাপ্তাহিক টার্গেট নির্ধারণ করুন।"
            )
        else:
            out.append(
                f"* **{r['FO_Name']}**: পারফরম্যান্স স্থিতিশীল — সঞ্চয় ও OTR ধরে রাখুন।"
            )
    return "\n".join(out)


def color_pos_good(val):
    if isinstance(val, (int, float)) and not np.isnan(val):
        if val > 0:
            return "background-color: #dcfce7; color: #166534;"
        if val < 0:
            return "background-color: #fee2e2; color: #991b1b;"
    return ""


def color_neg_good(val):
    if isinstance(val, (int, float)) and not np.isnan(val):
        if val > 0:
            return "background-color: #fee2e2; color: #991b1b;"
        if val < 0:
            return "background-color: #dcfce7; color: #166534;"
    return ""


# --- Session State Init ---
if "branch_list" not in st.session_state:
    st.session_state.branch_list = list(BRANCH_OPTIONS)
if "selected_branch" not in st.session_state:
    st.session_state.selected_branch = BRANCH_OPTIONS[0]
if "branch_dfs" not in st.session_state:
    st.session_state.branch_dfs = {b: make_empty_df(3) for b in BRANCH_OPTIONS}
if "branch_ver" not in st.session_state:
    st.session_state.branch_ver = {b: 0 for b in BRANCH_OPTIONS}
if "last_uploaded_id" not in st.session_state:
    st.session_state.last_uploaded_id = None
if "upload_meta" not in st.session_state:
    st.session_state.upload_meta = None
if "upload_status" not in st.session_state:
    st.session_state.upload_status = None

# --- Header & Branch Dropdown ---
st.title("📊 Periodical Progress AI Dashboard")

c_br1, c_br2 = st.columns([2, 1])
with c_br1:
    selected_branch = st.selectbox(
        "ব্রাঞ্চ নির্বাচন / পরিবর্তন করুন",
        options=st.session_state.branch_list,
        index=st.session_state.branch_list.index(st.session_state.selected_branch),
    )
    st.session_state.selected_branch = selected_branch
with c_br2:
    new_branch = st.text_input("নতুন ব্রাঞ্চ যুক্ত করুন", placeholder="যেমন: Patenga (125)")
    if st.button("ব্রাঞ্চ যুক্ত করুন") and new_branch.strip():
        nb = new_branch.strip()
        if nb not in st.session_state.branch_list:
            st.session_state.branch_list.append(nb)
            st.session_state.branch_dfs[nb] = make_empty_df(3)
            st.session_state.branch_ver[nb] = 0
        st.session_state.selected_branch = nb
        st.rerun()

active_branch = st.session_state.selected_branch
if active_branch not in st.session_state.branch_dfs:
    st.session_state.branch_dfs[active_branch] = make_empty_df(3)
    st.session_state.branch_ver[active_branch] = 0

# --- File Upload ---
uploaded = st.file_uploader(
    "ফাইল আপলোড করুন (.xls / HTML-xls / .xlsx / .csv / .pdf / .html)",
    type=["xls", "xlsx", "csv", "pdf", "html", "htm"],
)
if uploaded is not None:
    file_id = getattr(uploaded, "file_id", f"{uploaded.name}:{uploaded.size}")
    reload_clicked = st.button("ফাইল পুনরায় লোড করুন")
    if file_id != st.session_state.last_uploaded_id or reload_clicked:
        try:
            parsed_df, meta = parse_uploaded_file(uploaded)
            clean_parsed = sanitize_df(parsed_df, preserve_nan=False)
            target_branch = meta.get("branch") or active_branch
            if target_branch not in st.session_state.branch_list:
                st.session_state.branch_list.append(target_branch)
            st.session_state.branch_dfs[target_branch] = clean_parsed
            st.session_state.branch_ver[target_branch] = st.session_state.branch_ver.get(target_branch, 0) + 1
            st.session_state.selected_branch = target_branch
            active_branch = target_branch

            meta["rows"] = len(clean_parsed)
            st.session_state.upload_meta = meta
            st.session_state.last_uploaded_id = file_id
            st.session_state.upload_status = ("success", f"`{uploaded.name}` থেকে {len(clean_parsed)}টি সারি `{target_branch}`-এ লোড হয়েছে।")
            st.rerun()
        except Exception as e:
            st.session_state.upload_status = ("error", f"ফাইল পড়তে সমস্যা হয়েছে: {e}")
else:
    # ফাইল না থাকলে (বা সরিয়ে নিলে) আগের আপলোড-মেটা ক্লিয়ার রাখুন; ম্যানুয়াল স্টেট ফাঁকা রাখুন
    if st.session_state.last_uploaded_id is not None:
        st.session_state.last_uploaded_id = None
        st.session_state.upload_meta = None
        st.session_state.upload_status = None
        st.session_state.branch_dfs[active_branch] = make_empty_df(3)
        st.session_state.branch_ver[active_branch] = st.session_state.branch_ver.get(active_branch, 0) + 1
        st.rerun()

if st.session_state.upload_status:
    kind, msg = st.session_state.upload_status
    (st.success if kind == "success" else st.error)(msg)

# --- Initial File Info ---
