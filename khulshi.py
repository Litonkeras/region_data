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

DEFAULT_BRANCH = "Khulshi Branch"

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
    return enforce_dtypes(pd.DataFrame(data, columns=REQUIRED_COLS))


def enforce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return make_empty_df(3)
    d = df.copy()
    for col in REQUIRED_COLS:
        if col not in d.columns:
            d[col] = "" if col in ("FO_Code", "FO_Name") else np.nan
    d = d[REQUIRED_COLS].reset_index(drop=True)
    d["FO_Code"] = d["FO_Code"].fillna("").astype(str)
    d["FO_Name"] = d["FO_Name"].fillna("").astype(str)
    for col in NUMERIC_COLS:
        d[col] = pd.to_numeric(d[col], errors="coerce").astype("float64")
    return d


def clean_num(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip()
    if s == "":
        return np.nan
    s = re.sub(r"[^\d.\-]", "", s)
    try:
        return round(float(s), 2) if s not in ("", "-", ".", "-.") else np.nan
    except ValueError:
        return np.nan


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
    m_br = re.search(
        r"Branch Name\s*&\s*Code\s*:?\s*(.+?)(?=\s+Branch Address|\s+Reporting Date|$)",
        full_text,
        re.I,
    )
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

    def pick(candidates, default=np.nan, is_str=False):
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
    meta = {
        "file_name": uploaded_file.name,
        "size_kb": round(len(raw) / 1024, 2),
        "format": name.split(".")[-1].upper(),
    }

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


def apply_editor_delta(base_df: pd.DataFrame, editor_state: dict | None) -> pd.DataFrame:
    d = enforce_dtypes(base_df)
    if not isinstance(editor_state, dict):
        return d

    edited_rows = editor_state.get("edited_rows") or {}
    for row_idx, changes in edited_rows.items():
        idx = int(row_idx)
        if idx in d.index and isinstance(changes, dict):
            for col, val in changes.items():
                if col in NUMERIC_COLS:
                    d.loc[idx, col] = clean_num(val)
                elif col in REQUIRED_COLS:
                    d.loc[idx, col] = "" if val is None else str(val)

    added_rows = editor_state.get("added_rows") or []
    if added_rows:
        new_recs = []
        for row in added_rows:
            rec = {c: ("" if c in ("FO_Code", "FO_Name") else np.nan) for c in REQUIRED_COLS}
            if isinstance(row, dict):
                for col, val in row.items():
                    if col in NUMERIC_COLS:
                        rec[col] = clean_num(val)
                    elif col in REQUIRED_COLS:
                        rec[col] = "" if val is None else str(val)
            new_recs.append(rec)
        d = pd.concat([d, pd.DataFrame(new_recs, columns=REQUIRED_COLS)], ignore_index=True)

    deleted_rows = editor_state.get("deleted_rows") or []
    if deleted_rows:
        drop_idx = [int(i) for i in deleted_rows if int(i) in d.index]
        if drop_idx:
            d = d.drop(index=drop_idx).reset_index(drop=True)

    return enforce_dtypes(d)


def compute_comparison(df: pd.DataFrame) -> pd.DataFrame:
    d = enforce_dtypes(df)
    for col in NUMERIC_COLS:
        d[col] = d[col].fillna(0.00).round(2)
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
if "active_branch" not in st.session_state:
    st.session_state.active_branch = DEFAULT_BRANCH
if "base_df" not in st.session_state:
    st.session_state.base_df = make_empty_df(3)
if "editor_ver" not in st.session_state:
    st.session_state.editor_ver = 0
if "last_uploaded_id" not in st.session_state:
    st.session_state.last_uploaded_id = None
if "upload_meta" not in st.session_state:
    st.session_state.upload_meta = None
if "upload_status" not in st.session_state:
    st.session_state.upload_status = None

st.title("📊 Periodical Progress AI Dashboard")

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
            clean_parsed = enforce_dtypes(parsed_df)
            if meta.get("branch"):
                st.session_state.active_branch = meta["branch"]
            st.session_state.base_df = clean_parsed
            st.session_state.editor_ver += 1
            meta["rows"] = len(clean_parsed)
            st.session_state.upload_meta = meta
            st.session_state.last_uploaded_id = file_id
            st.session_state.upload_status = ("success", f"`{uploaded.name}` থেকে {len(clean_parsed)}টি সারি লোড হয়েছে।")
            st.rerun()
        except Exception as e:
            st.session_state.upload_status = ("error", f"ফাইল পড়তে সমস্যা হয়েছে: {e}")
else:
    if st.session_state.last_uploaded_id is not None:
        st.session_state.last_uploaded_id = None
        st.session_state.upload_meta = None
        st.session_state.upload_status = None
        st.session_state.active_branch = DEFAULT_BRANCH
        st.session_state.base_df = make_empty_df(3)
        st.session_state.editor_ver += 1
        st.rerun()

if st.session_state.upload_status:
    kind, msg = st.session_state.upload_status
    (st.success if kind == "success" else st.error)(msg)

active_branch = st.session_state.active_branch
editor_key = f"editor_{st.session_state.editor_ver}"

# --- Initial File Info ---
if st.session_state.upload_meta:
    st.subheader("০. আপলোডকৃত ফাইলের প্রাথমিক তথ্য")
    m = st.session_state.upload_meta
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("ফাইল", m.get("file_name", "-"))
    mc2.metric("ফরম্যাট / সাইজ", f"{m.get('format', '-')} ({m.get('size_kb', 0):.2f} KB)")
    mc3.metric("রিপোর্টিং সময়", m.get("reporting_date") or "-")
    mc4.metric("মোট FO সারি", f"{m.get('rows', 0)}")
    st.dataframe(st.session_state.base_df.head(5), use_container_width=True, hide_index=True)

# --- Manual Editable Grid ---
h_col1, h_col2, h_col3 = st.columns([3, 1, 1])
with h_col1:
    st.subheader(f"১. ম্যানুয়াল এডিটযোগ্য ডেটা — {active_branch}")
with h_col2:
    save_clicked = st.button("পরিবর্তন সেভ করুন")
with h_col3:
    if st.button("সব সেল ফাঁকা করুন"):
        st.session_state.base_df = make_empty_df(3)
        st.session_state.editor_ver += 1
        st.rerun()

column_config = {
    "FO_Code": st.column_config.TextColumn("FO Code", disabled=False),
    "FO_Name": st.column_config.TextColumn("Staff / FO Name", disabled=False),
}
for col in NUMERIC_COLS:
    column_config[col] = st.column_config.NumberColumn(col, format="%.2f", disabled=False)

st.data_editor(
    st.session_state.base_df,
    num_rows="dynamic",
    use_container_width=True,
    column_config=column_config,
    key=editor_key,
)

working_df = apply_editor_delta(st.session_state.base_df, st.session_state.get(editor_key))

if save_clicked:
    st.session_state.base_df = working_df.copy()
    st.session_state.editor_ver += 1
    st.success("ম্যানুয়াল পরিবর্তন সেভ হয়েছে।")
    st.rerun()

# --- Quick Cell Editor Fallback ---
with st.expander("নির্দিষ্ট সারি/সেল দ্রুত পরিবর্তন করুন (গ্রিডে টাইপ না হলে)"):
    row_options = list(range(len(working_df)))
    sel_row = st.selectbox(
        "সারি নির্বাচন করুন (0 থেকে শুরু)",
        options=row_options,
        format_func=lambda i: f"Row {i} — {working_df.loc[i, 'FO_Name'] or 'খালি'}",
    )
    with st.form("quick_row_form"):
        qf1, qf2 = st.columns(2)
        q_code = qf1.text_input("FO Code", value=str(working_df.loc[sel_row, "FO_Code"]))
        q_name = qf2.text_input("Staff / FO Name", value=str(working_df.loc[sel_row, "FO_Name"]))
        q_vals = {}
        q_cols = st.columns(4)
        for idx_c, col in enumerate(NUMERIC_COLS):
            cur_val = working_df.loc[sel_row, col]
            init_val = None if pd.isna(cur_val) else float(cur_val)
            q_vals[col] = q_cols[idx_c % 4].number_input(
                col,
                value=init_val,
                format="%.2f",
                key=f"q_{sel_row}_{col}_{st.session_state.editor_ver}",
            )
        if st.form_submit_button("সারি আপডেট করুন"):
            updated = working_df.copy()
            updated.loc[sel_row, "FO_Code"] = q_code
            updated.loc[sel_row, "FO_Name"] = q_name
            for col, val in q_vals.items():
                updated.loc[sel_row, col] = np.nan if val is None else round(float(val), 2)
            st.session_state.base_df = enforce_dtypes(updated)
            st.session_state.editor_ver += 1
            st.rerun()

# --- Comparison & KPIs ---
comp = compute_comparison(working_df)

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
st.dataframe(styled, use_container_width=True, hide_index=True)

st.subheader("৩. বকেয়ার পূর্বের ও বর্তমানের পার্থক্য ও অর্জনের হার")
due_cols = ["FO_Code", "FO_Name", "Due_Prev", "Due_Curr", "Due_Diff", "Due_Ach_%"]
due_fmt = {c: "{:.2f}" for c in due_cols if c not in ("FO_Code", "FO_Name")}
due_styled = comp[due_cols].style.format(due_fmt).map(color_neg_good, subset=["Due_Diff"])
st.dataframe(due_styled, use_container_width=True, hide_index=True)

st.subheader("৪. ML স্যুট (IsolationForest + LOF + KMeans + Ridge)")
ml_df = run_ml_suite(comp)
st.dataframe(
    ml_df.style.format({
        "OTR_Curr": "{:.2f}",
        "PAR_Curr": "{:.2f}",
        "Due_Curr": "{:.2f}",
        "Loan_Diff": "{:.2f}",
        "Savings_Diff": "{:.2f}",
        "Projected_Next_OTR": "{:.2f}",
    }),
    use_container_width=True,
    hide_index=True,
)

st.subheader("৫. ভবিষ্যৎ করণীয় (LLM / AI পরামর্শ)")
st.markdown(generate_llm_advice(active_branch, comp, ml_df))
