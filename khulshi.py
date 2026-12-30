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
    "Khulshi Branch",
    "Agrabad Branch",
    "Pahartali Branch",
    "Halishahar Branch",
    "Bahaddarhat Branch",
]

DEFAULT_STAFF_OPTIONS = [
    "Md Asadul Islam",
    "MD ABDUL KADER",
    "MD JUEL RANA",
    "New Field Officer 1",
    "New Field Officer 2",
]

DEFAULT_ROWS = [
    {
        "FO_Code": "2061",
        "FO_Name": "Md Asadul Islam",
        "Member_Prev": 15.00, "Member_Curr": 16.00,
        "Borrower_Prev": 9.00, "Borrower_Curr": 10.00,
        "Savings_Prev": 156015.00, "Savings_Curr": 177343.00,
        "Loan_Prev": 830225.71, "Loan_Curr": 888858.80,
        "Due_Prev": 0.00, "Due_Curr": 0.00,
        "OTR_Prev": 100.00, "OTR_Curr": 100.00,
        "PAR_Prev": 0.00, "PAR_Curr": 0.00,
    },
    {
        "FO_Code": "2171",
        "FO_Name": "MD ABDUL KADER",
        "Member_Prev": 147.00, "Member_Curr": 140.00,
        "Borrower_Prev": 92.00, "Borrower_Curr": 86.00,
        "Savings_Prev": 1411799.00, "Savings_Curr": 1286220.00,
        "Loan_Prev": 6146190.84, "Loan_Curr": 5836496.13,
        "Due_Prev": 191421.70, "Due_Curr": 324128.52,
        "OTR_Prev": 100.00, "OTR_Curr": 82.18,
        "PAR_Prev": 0.00, "PAR_Curr": 17.16,
    },
    {
        "FO_Code": "2926",
        "FO_Name": "MD JUEL RANA",
        "Member_Prev": 266.00, "Member_Curr": 266.00,
        "Borrower_Prev": 167.00, "Borrower_Curr": 170.00,
        "Savings_Prev": 4315236.00, "Savings_Curr": 4510651.00,
        "Loan_Prev": 768425.04, "Loan_Curr": 1034975.58,
        "Due_Prev": 768425.04, "Due_Curr": 1034975.58,
        "OTR_Prev": 100.00, "OTR_Curr": 88.28,
        "PAR_Prev": 0.00, "PAR_Curr": 13.97,
    },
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
        "FO_Name": pick(["fo_name", "field officer name", "staff", "name"], "Unknown", True).astype(str),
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

    # 1) HTML-disguised .xls / .html
    if name.endswith((".html", ".htm")) or (name.endswith(".xls") and is_html_content(raw)):
        df, h_meta = parse_html_xls(raw)
        meta.update(h_meta)
        if not df.empty:
            return df, meta
        raise ValueError("HTML/XLS ফাইলে ফিল্ড অফিসারের সারি পাওয়া যায়নি।")

    # 2) CSV
    if name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw))
        meta["sheets"] = ["CSV"]
        mapped = map_dataframe_columns(df)
        if not mapped.empty:
            return mapped, meta
        raise ValueError("CSV ফাইলে ডেটা পাওয়া যায়নি।")

    # 3) Real Excel (.xlsx / .xls) with named + positional fallback
    if name.endswith((".xlsx", ".xls")):
        engine = "openpyxl" if name.endswith(".xlsx") else "xlrd"
        xls = pd.ExcelFile(io.BytesIO(raw), engine=engine)
        meta["sheets"] = xls.sheet_names
        for sheet in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet)
            mapped = map_dataframe_columns(df)
            has_named = any(k in [str(c).strip().lower() for c in df.columns] for k in ("fo_name", "field officer name", "member_curr", "savings_curr", "loan_curr"))
            if has_named and not mapped.empty:
                meta["active_sheet"] = sheet
                return mapped, meta

            raw_sheet = pd.read_excel(xls, sheet_name=sheet, header=None)
            pos_df = extract_positional_from_raw_sheet(raw_sheet)
            if not pos_df.empty:
                meta["active_sheet"] = sheet
                return pos_df, meta

        # Last-resort: return first non-empty sheet mapped with defaults so user can edit
        first_df = pd.read_excel(xls, sheet_name=xls.sheet_names[0])
        if not first_df.empty:
            meta["active_sheet"] = xls.sheet_names[0]
            return map_dataframe_columns(first_df), meta
        raise ValueError("Excel শিটে মানানসই ডেটা কলাম পাওয়া যায়নি।")

    # 4) PDF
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


def sanitize_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        d = pd.DataFrame(DEFAULT_ROWS)
    else:
        d = df.copy()
    for col in REQUIRED_COLS:
        if col not in d.columns:
            d[col] = 100.00 if col == "OTR_Prev" else (0.00 if col in NUMERIC_COLS else "")
    d = d[REQUIRED_COLS].copy()
    d["FO_Code"] = d["FO_Code"].fillna("").astype(str)
    d["FO_Name"] = d["FO_Name"].fillna("Unknown").astype(str)
    for col in NUMERIC_COLS:
        d[col] = pd.to_numeric(d[col], errors="coerce").fillna(0.00).round(2)
    return d


def compute_comparison(df: pd.DataFrame) -> pd.DataFrame:
    d = sanitize_df(df)
    for metric in ["Member", "Borrower", "Savings", "Loan", "Due"]:
        prev = d[f"{metric}_Prev"]
        curr = d[f"{metric}_Curr"]
        d[f"{metric}_Diff"] = (curr - prev).round(2)
        d[f"{metric}_Ach_%"] = np.where(prev != 0, (curr / prev) * 100.0, np.nan)
        d[f"{metric}_Ach_%"] = np.round(d[f"{metric}_Ach_%"], 2)
    d["OTR_Diff"] = (d["OTR_Curr"] - d["OTR_Prev"]).round(2)
    d["PAR_Diff"] = (d["PAR_Curr"] - d["PAR_Prev"]).round(2)
    return d


def run_ml_suite(comp: pd.DataFrame) -> pd.DataFrame:
    res = comp[["FO_Code", "FO_Name", "OTR_Curr", "PAR_Curr", "Due_Curr", "Loan_Diff", "Savings_Diff"]].copy()
    n = len(res)
    if n >= 2:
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
        res["Anomaly_Status"] = "পর্যাপ্ত ডেটা নেই"
        res["Cluster_Group"] = "Group-1"
        res["Projected_Next_OTR"] = res["OTR_Curr"].round(2)
    return res


def generate_llm_advice(branch_name: str, comp: pd.DataFrame, ml_df: pd.DataFrame) -> str:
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
for key, val in {
    "editor_key_id": 0,
    "editor_df": sanitize_df(pd.DataFrame(DEFAULT_ROWS)),
    "branch_list": list(BRANCH_OPTIONS),
    "selected_branch": BRANCH_OPTIONS[0],
    "staff_list": list(DEFAULT_STAFF_OPTIONS),
    "last_uploaded_id": None,
    "upload_meta": None,
    "upload_status": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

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
        st.session_state.selected_branch = nb
        st.rerun()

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
            st.session_state.editor_df = sanitize_df(parsed_df)
            for name_val in st.session_state.editor_df["FO_Name"].unique():
                if name_val and name_val not in st.session_state.staff_list:
                    st.session_state.staff_list.append(name_val)
            if meta.get("branch"):
                br = meta["branch"]
                if br not in st.session_state.branch_list:
                    st.session_state.branch_list.append(br)
                st.session_state.selected_branch = br
            meta["rows"] = len(st.session_state.editor_df)
            st.session_state.upload_meta = meta
            st.session_state.last_uploaded_id = file_id
            st.session_state.editor_key_id += 1
            st.session_state.upload_status = ("success", f"`{uploaded.name}` থেকে {len(st.session_state.editor_df)}টি সারি লোড হয়েছে।")
            st.rerun()
        except Exception as e:
            st.session_state.upload_status = ("error", f"ফাইল পড়তে সমস্যা হয়েছে: {e}")

if st.session_state.upload_status:
    kind, msg = st.session_state.upload_status
    (st.success if kind == "success" else st.error)(msg)

# --- Initial File Info ---
if st.session_state.upload_meta:
    st.subheader("০. আপলোডকৃত ফাইলের প্রাথমিক তথ্য")
    m = st.session_state.upload_meta
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("ফাইল", m.get("file_name", "-"))
    mc2.metric("ফরম্যাট / সাইজ", f"{m.get('format', '-')} ({m.get('size_kb', 0):.2f} KB)")
    mc3.metric("রিপোর্টিং সময়", m.get("reporting_date") or "-")
    mc4.metric("মোট FO সারি", f"{m.get('rows', 0):.2f}")
    st.dataframe(st.session_state.editor_df.head(5), use_container_width=True)

# --- Staff Dropdown Management ---
with st.expander("স্টাফ/FO ড্রপডাউন লিস্টে নতুন নাম যুক্ত করুন"):
    new_staff = st.text_input("নতুন স্টাফের নাম", placeholder="যেমন: Md Karim Uddin")
    if st.button("স্টাফ যুক্ত করুন") and new_staff.strip():
        ns = new_staff.strip()
        if ns not in st.session_state.staff_list:
            st.session_state.staff_list.append(ns)
            st.rerun()

# --- Manual Editable Grid ---
st.subheader(f"১. ম্যানুয়াল এডিটযোগ্য ডেটা — {st.session_state.selected_branch}")
staff_options = sorted(
    set(st.session_state.staff_list) | set(st.session_state.editor_df["FO_Name"].dropna().astype(str))
)

column_config = {
    "FO_Code": st.column_config.TextColumn("FO Code"),
    "FO_Name": st.column_config.SelectboxColumn("Staff / FO Name", options=staff_options, required=True),
}
for col in NUMERIC_COLS:
    column_config[col] = st.column_config.NumberColumn(col, step=0.01, format="%.2f")

editor_key = f"main_editor_{st.session_state.editor_key_id}"

def _sync_editor():
    state_val = st.session_state.get(editor_key)
    if isinstance(state_val, dict):
        base = st.session_state.editor_df.copy()
        for row_idx, changes in state_val.get("edited_rows", {}).items():
            idx = int(row_idx)
            if idx in base.index:
                for col, val in changes.items():
                    if col in NUMERIC_COLS:
                        base.loc[idx, col] = clean_num(val)
                    else:
                        base.loc[idx, col] = "" if val is None else str(val)
        for new_row in state_val.get("added_rows", []):
            row_dict = {c: (100.00 if c == "OTR_Prev" else (0.00 if c in NUMERIC_COLS else "")) for c in REQUIRED_COLS}
            for col, val in new_row.items():
                row_dict[col] = clean_num(val) if col in NUMERIC_COLS else ("" if val is None else str(val))
            base = pd.concat([base, pd.DataFrame([row_dict])], ignore_index=True)
        deleted = state_val.get("deleted_rows", [])
        if deleted:
            base = base.drop(index=[int(i) for i in deleted if int(i) in base.index]).reset_index(drop=True)
        st.session_state.editor_df = base

edited_df = st.data_editor(
    st.session_state.editor_df,
    num_rows="dynamic",
    use_container_width=True,
    column_config=column_config,
    key=editor_key,
    on_change=_sync_editor,
)
st.session_state.editor_df = edited_df

# --- Comparison & KPIs ---
comp = compute_comparison(st.session_state.editor_df)

c1, c2, c3, c4 = st.columns(4)
for col_ui, metric, label in [
    (c1, "Member", "সদস্য"),
    (c2, "Borrower", "ঋণী"),
    (c3, "Savings", "সঞ্চয়"),
    (c4, "Loan", "ঋণস্থিতি"),
]:
    prev_s, curr_s = comp[f"{metric}_Prev"].sum(), comp[f"{metric}_Curr"].sum()
    pct = (curr_s / prev_s * 100.00) if prev_s else 0.00
    col_ui.metric(label, f"{curr_s:,.2f}", f"{curr_s - prev_s:+,.2f} ({pct:.2f}%)")

st.subheader("২. পূর্বের ও বর্তমানের তুলনা, পার্থক্য ও অর্জনের হার")
display_cols = [
    "FO_Code", "FO_Name",
    "Member_Prev", "Member_Curr", "Member_Diff", "Member_Ach_%",
    "Borrower_Prev", "Borrower_Curr", "Borrower_Diff", "Borrower_Ach_%",
    "Savings_Prev", "Savings_Curr", "Savings_Diff", "Savings_Ach_%",
    "Loan_Prev", "Loan_Curr", "Loan_Diff", "Loan_Ach_%",
    "OTR_Prev", "OTR_Curr", "OTR_Diff",
    "PAR_Prev", "PAR_Curr", "PAR_Diff",
]
num_fmt = {c: "{:.2f}" for c in display_cols if c not in ("FO_Code", "FO_Name")}
styled = (
    comp[display_cols]
    .style.format(num_fmt)
    .map(color_pos_good, subset=["Member_Diff", "Borrower_Diff", "Savings_Diff", "Loan_Diff", "OTR_Diff"])
    .map(color_neg_good, subset=["PAR_Diff"])
)
st.dataframe(styled, use_container_width=True)

st.subheader("৩. বকেয়ার পূর্বের ও বর্তমানের পার্থক্য ও অর্জনের হার")
due_cols = ["FO_Code", "FO_Name", "Due_Prev", "Due_Curr", "Due_Diff", "Due_Ach_%"]
due_fmt = {c: "{:.2f}" for c in due_cols if c not in ("FO_Code", "FO_Name")}
due_styled = comp[due_cols].style.format(due_fmt).map(color_neg_good, subset=["Due_Diff"])
st.dataframe(due_styled, use_container_width=True)

st.subheader("৪. ML স্যুট (IsolationForest + LOF + KMeans + Ridge)")
ml_df = run_ml_suite(comp)
st.dataframe(ml_df.style.format({"OTR_Curr": "{:.2f}", "PAR_Curr": "{:.2f}", "Due_Curr": "{:.2f}", "Loan_Diff": "{:.2f}", "Savings_Diff": "{:.2f}", "Projected_Next_OTR": "{:.2f}"}), use_container_width=True)

st.subheader("৫. ভবিষ্যৎ করণীয় (LLM / AI পরামর্শ)")
st.markdown(generate_llm_advice(st.session_state.selected_branch, comp, ml_df))
