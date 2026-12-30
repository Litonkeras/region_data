import io
import os
import re
import numpy as np
import pandas as pd
import streamlit as st
from lxml import html as lh
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge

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
        "Member_Prev": 15.0, "Member_Curr": 16.0,
        "Borrower_Prev": 9.0, "Borrower_Curr": 10.0,
        "Savings_Prev": 156015.0, "Savings_Curr": 177343.0,
        "Loan_Prev": 830225.71, "Loan_Curr": 888858.80,
        "OTR_Prev": 100.0, "OTR_Curr": 100.0,
        "PAR_Prev": 0.0, "PAR_Curr": 0.0,
    },
    {
        "FO_Code": "2171",
        "FO_Name": "MD ABDUL KADER",
        "Member_Prev": 147.0, "Member_Curr": 140.0,
        "Borrower_Prev": 92.0, "Borrower_Curr": 86.0,
        "Savings_Prev": 1411799.0, "Savings_Curr": 1286220.0,
        "Loan_Prev": 6146190.84, "Loan_Curr": 5836496.13,
        "OTR_Prev": 100.0, "OTR_Curr": 82.18,
        "PAR_Prev": 0.0, "PAR_Curr": 17.16,
    },
    {
        "FO_Code": "2926",
        "FO_Name": "MD JUEL RANA",
        "Member_Prev": 266.0, "Member_Curr": 266.0,
        "Borrower_Prev": 167.0, "Borrower_Curr": 170.0,
        "Savings_Prev": 4315236.0, "Savings_Curr": 4510651.0,
        "Loan_Prev": 22569152.46, "Loan_Curr": 23532445.03,
        "OTR_Prev": 100.0, "OTR_Curr": 88.28,
        "PAR_Prev": 0.0, "PAR_Curr": 13.97,
    },
]

NUMERIC_COLS = [
    "Member_Prev", "Member_Curr",
    "Borrower_Prev", "Borrower_Curr",
    "Savings_Prev", "Savings_Curr",
    "Loan_Prev", "Loan_Curr",
    "OTR_Prev", "OTR_Curr",
    "PAR_Prev", "PAR_Curr",
]

REQUIRED_COLS = ["FO_Code", "FO_Name"] + NUMERIC_COLS


def clean_num(val) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    s = re.sub(r"[^\d.\-]", "", str(val).strip())
    try:
        return float(s) if s not in ("", "-", ".", "-.") else 0.0
    except ValueError:
        return 0.0


def cells_to_record(cells: list[str]) -> dict | None:
    if len(cells) < 10 or not re.fullmatch(r"\d+", cells[0].strip()):
        return None
    # SDI Periodical Progress 29-column layout
    if len(cells) >= 28:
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
            "OTR_Prev": 100.0,
            "OTR_Curr": clean_num(cells[27]),
            "PAR_Prev": 0.0,
            "PAR_Curr": clean_num(cells[28]) if len(cells) > 28 else 0.0,
        }
    return None


def parse_html_xls(raw: bytes) -> tuple[pd.DataFrame, str | None]:
    text = raw.decode("utf-8", errors="replace")
    doc = lh.fromstring(text)

    detected_branch = None
    full_text = " ".join(doc.xpath("//text()"))
    m = re.search(r"Branch Name\s*&\s*Code\s*:?\s*([^\n\r]+?)(?=\s+Branch Address|\s+Reporting Date|$)", full_text, re.I)
    if m:
        detected_branch = re.sub(r"\s+", " ", m.group(1)).strip()

    records = []
    for tr in doc.xpath("//table//tr"):
        cells = [re.sub(r"\s+", " ", td.text_content()).strip() for td in tr.xpath("./th|./td")]
        rec = cells_to_record(cells)
        if rec:
            records.append(rec)

    return pd.DataFrame(records), detected_branch


def map_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {c.strip().lower(): c for c in df.columns if isinstance(c, str)}

    def pick(candidates, default=0.0, is_str=False):
        for cand in candidates:
            if cand.lower() in col_map:
                return df[col_map[cand.lower()]]
        return pd.Series(["" if is_str else default] * len(df))

    fo_code = pick(["fo_code", "field officer code", "code", "ফিল্ড অফিসার কোড"], "", True)
    fo_name = pick(["fo_name", "field officer name", "staff", "name", "নাম"], "Unknown", True)

    out = pd.DataFrame({
        "FO_Code": fo_code.astype(str),
        "FO_Name": fo_name.astype(str),
        "Member_Prev": pick(["member_prev", "member prev", "prev member", "সদস্য পূর্ব"]).map(clean_num),
        "Member_Curr": pick(["member_curr", "member curr", "curr member", "member balance", "সদস্য বর্তমান"]).map(clean_num),
        "Borrower_Prev": pick(["borrower_prev", "borrower prev", "prev borrower", "ঋণী পূর্ব"]).map(clean_num),
        "Borrower_Curr": pick(["borrower_curr", "borrower curr", "curr borrower", "borrower no", "ঋণী বর্তমান"]).map(clean_num),
        "Savings_Prev": pick(["savings_prev", "savings prev", "savings balance", "সঞ্চয় পূর্ব"]).map(clean_num),
        "Savings_Curr": pick(["savings_curr", "savings curr", "সঞ্চয় বর্তমান"]).map(clean_num),
        "Loan_Prev": pick(["loan_prev", "loan prev", "loan outstanding", "ঋণস্থিতি পূর্ব"]).map(clean_num),
        "Loan_Curr": pick(["loan_curr", "loan curr", "ঋণস্থিতি বর্তমান"]).map(clean_num),
        "OTR_Prev": 100.0,
        "OTR_Curr": pick(["otr_curr", "otr", "curr otr", "ওটিআর"]).map(clean_num),
        "PAR_Prev": 0.0,
        "PAR_Curr": pick(["par_curr", "par", "curr par", "পার"]).map(clean_num),
    })
    return out


def parse_uploaded_file(uploaded_file) -> tuple[pd.DataFrame, str | None]:
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    stripped = raw.lstrip(b"\xef\xbb\xbf \t\r\n")

    # 1) HTML-disguised .xls / .html
    if name.endswith((".html", ".htm")) or (name.endswith(".xls") and stripped.startswith(b"<")):
        df, branch = parse_html_xls(raw)
        if not df.empty:
            return df, branch
        raise ValueError("HTML/XLS ফাইলে ফিল্ড অফিসারের সারি পাওয়া যায়নি।")

    # 2) CSV
    if name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw))
        return map_dataframe_columns(df), None

    # 3) Real Excel (.xlsx / .xls)
    if name.endswith((".xlsx", ".xls")):
        engine = "openpyxl" if name.endswith(".xlsx") else "xlrd"
        xls = pd.ExcelFile(io.BytesIO(raw), engine=engine)
        for sheet in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet)
            mapped = map_dataframe_columns(df)
            if (mapped[["Member_Curr", "Savings_Curr", "Loan_Curr"]].sum().sum() > 0) or ("fo_name" in [c.lower() for c in df.columns]):
                return mapped, None
        raise ValueError("Excel শিটে মানানসই ডেটা কলাম পাওয়া যায়নি।")

    # 4) PDF
    if name.endswith(".pdf"):
        import pdfplumber
        records = []
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            for page in pdf.pages:
                for tbl in page.extract_tables() or []:
                    for row in tbl:
                        cells = [re.sub(r"\s+", " ", c).strip() if c else "" for c in row]
                        rec = cells_to_record(cells)
                        if rec:
                            records.append(rec)
        if records:
            return pd.DataFrame(records), None
        raise ValueError("PDF টেবিল থেকে ফিল্ড অফিসারের সারি পড়া যায়নি।")

    raise ValueError("অসমর্থিত ফাইল ফরম্যাট।")


def normalize_editor_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        d = pd.DataFrame(DEFAULT_ROWS)
    else:
        d = df.copy()
    for col in REQUIRED_COLS:
        if col not in d.columns:
            d[col] = 100.0 if col == "OTR_Prev" else (0.0 if col in NUMERIC_COLS else "")
    d = d[REQUIRED_COLS].copy()
    d["FO_Code"] = d["FO_Code"].fillna("").astype(str)
    d["FO_Name"] = d["FO_Name"].fillna("Unknown").astype(str)
    for col in NUMERIC_COLS:
        d[col] = pd.to_numeric(d[col], errors="coerce").fillna(0.0).astype(float)
    d["OTR_Prev"] = 100.0
    d["PAR_Prev"] = 0.0
    return d


def compute_comparison(df: pd.DataFrame) -> pd.DataFrame:
    d = normalize_editor_df(df)
    for metric in ["Member", "Borrower", "Savings", "Loan"]:
        prev = d[f"{metric}_Prev"]
        curr = d[f"{metric}_Curr"]
        d[f"{metric}_Diff"] = curr - prev
        d[f"{metric}_Ach_%"] = np.where(prev != 0, (curr / prev) * 100.0, np.nan)
    d["OTR_Diff"] = d["OTR_Curr"] - d["OTR_Prev"]
    d["PAR_Diff"] = d["PAR_Curr"] - d["PAR_Prev"]
    return d


def run_sklearn_analysis(comp: pd.DataFrame) -> pd.DataFrame:
    res = comp[["FO_Code", "FO_Name", "OTR_Curr", "PAR_Curr", "Loan_Diff", "Savings_Diff"]].copy()
    if len(res) >= 2:
        X = res[["OTR_Curr", "PAR_Curr", "Loan_Diff", "Savings_Diff"]].values
        iso = IsolationForest(contamination="auto", random_state=42)
        anom = iso.fit_predict(X)
        res["Anomaly_Flag"] = np.where(anom == -1, "ঝুঁকিপূর্ণ/ব্যতিক্রম", "স্বাভাবিক")

        model = Ridge(alpha=1.0)
        y_target = np.clip(res["OTR_Curr"].values - 0.15 * res["PAR_Curr"].values + 5.0, 0, 100)
        model.fit(X, y_target)
        res["Projected_Next_OTR"] = np.clip(model.predict(X), 0, 100).round(2)
    else:
        res["Anomaly_Flag"] = "পর্যাপ্ত ডেটা নেই"
        res["Projected_Next_OTR"] = res["OTR_Curr"]
    return res


def generate_llm_advice(branch_name: str, comp: pd.DataFrame, ml_df: pd.DataFrame) -> str:
    lines = [
        f"- {r['FO_Name']} ({r['FO_Code']}): Member {r['Member_Diff']:+.0f} ({r['Member_Ach_%']:.1f}%), "
        f"Savings {r['Savings_Diff']:+,.0f}, Loan {r['Loan_Diff']:+,.0f}, "
        f"OTR {r['OTR_Curr']:.2f}% (vs 100), PAR {r['PAR_Curr']:.2f}% (vs 0)"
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
        prefix = "(OPENAI_API_KEY সেট নেই — অটো-রুল ও ML পরামর্শ দেখানো হলো)\n\n"

    out = [prefix]
    for _, r in comp.iterrows():
        flag = ml_df.loc[ml_df["FO_Code"] == r["FO_Code"], "Anomaly_Flag"].values[0]
        if r["PAR_Curr"] >= 10 or r["OTR_Curr"] < 90 or flag != "স্বাভাবিক":
            out.append(
                f"* **{r['FO_Name']}**: PAR `{r['PAR_Curr']:.2f}%`, OTR `{r['OTR_Curr']:.2f}%` — "
                f"ওভারডিউ/এক্সপায়ার্ড লোন ভিজিট বাড়ান এবং নতুন ঋণ বিতরণে সতর্ক থাকুন।"
            )
        elif r["Member_Diff"] < 0:
            out.append(
                f"* **{r['FO_Name']}**: সদস্য কমেছে `{r['Member_Diff']:.0f}` — ড্রপআউট কারণ যাচাই করে গ্রুপ মিটিং করুন।"
            )
        else:
            out.append(
                f"* **{r['FO_Name']}**: পারফরম্যান্স ভালো — সঞ্চয় প্রবৃদ্ধি ও OTR ১০০% ধরে রাখুন।"
            )
    return "\n".join(out)


def color_diff(val):
    if isinstance(val, (int, float)) and not np.isnan(val):
        if val > 0:
            return "background-color: #dcfce7; color: #166534;"
        if val < 0:
            return "background-color: #fee2e2; color: #991b1b;"
    return ""


def color_par(val):
    if isinstance(val, (int, float)) and not np.isnan(val):
        if val > 0:
            return "background-color: #fee2e2; color: #991b1b;"
        if val < 0:
            return "background-color: #dcfce7; color: #166534;"
    return ""


# --- Session State Init ---
if "data_version" not in st.session_state:
    st.session_state.data_version = 0
if "editor_df" not in st.session_state:
    st.session_state.editor_df = normalize_editor_df(pd.DataFrame(DEFAULT_ROWS))
if "branch_list" not in st.session_state:
    st.session_state.branch_list = list(BRANCH_OPTIONS)
if "selected_branch" not in st.session_state:
    st.session_state.selected_branch = BRANCH_OPTIONS[0]
if "staff_list" not in st.session_state:
    st.session_state.staff_list = list(DEFAULT_STAFF_OPTIONS)
if "last_uploaded_id" not in st.session_state:
    st.session_state.last_uploaded_id = None
if "upload_status" not in st.session_state:
    st.session_state.upload_status = None

# --- Header & Branch Selector ---
st.title("📊 Periodical Progress ড্যাশবোর্ড")

top_l, top_r = st.columns([2, 1])
with top_l:
    selected_branch = st.selectbox(
        "ব্রাঞ্চ নির্বাচন / পরিবর্তন করুন",
        options=st.session_state.branch_list,
        index=st.session_state.branch_list.index(st.session_state.selected_branch),
    )
    st.session_state.selected_branch = selected_branch

with top_r:
    new_branch = st.text_input("নতুন ব্রাঞ্চ নাম যুক্ত করুন", placeholder="যেমন: Patenga (125)")
    if st.button("ব্রাঞ্চ যুক্ত করুন") and new_branch.strip():
        nb = new_branch.strip()
        if nb not in st.session_state.branch_list:
            st.session_state.branch_list.append(nb)
        st.session_state.selected_branch = nb
        st.rerun()

# --- File Upload (Auto-load on new file_id) ---
uploaded = st.file_uploader(
    "ফাইল আপলোড করুন (.xls / HTML-xls / .xlsx / .csv / .pdf)",
    type=["xls", "xlsx", "csv", "pdf", "html", "htm"],
)
if uploaded is not None:
    file_id = getattr(uploaded, "file_id", f"{uploaded.name}:{uploaded.size}")
    reload_clicked = st.button("ফাইল পুনরায় লোড করুন")
    if file_id != st.session_state.last_uploaded_id or reload_clicked:
        try:
            parsed_df, det_branch = parse_uploaded_file(uploaded)
            st.session_state.editor_df = normalize_editor_df(parsed_df)
            for name_val in st.session_state.editor_df["FO_Name"].unique():
                if name_val and name_val not in st.session_state.staff_list:
                    st.session_state.staff_list.append(name_val)
            if det_branch:
                if det_branch not in st.session_state.branch_list:
                    st.session_state.branch_list.append(det_branch)
                st.session_state.selected_branch = det_branch
            st.session_state.last_uploaded_id = file_id
            st.session_state.data_version += 1
            st.session_state.upload_status = ("success", f"`{uploaded.name}` থেকে {len(st.session_state.editor_df)}টি সারি লোড হয়েছে।")
            st.rerun()
        except Exception as e:
            st.session_state.upload_status = ("error", f"ফাইল পড়তে সমস্যা হয়েছে: {e}")

if st.session_state.upload_status:
    kind, msg = st.session_state.upload_status
    (st.success if kind == "success" else st.error)(msg)

# --- Staff Dropdown Management ---
with st.expander("স্টাফ/FO ড্রপডাউন লিস্টে নতুন নাম যুক্ত করুন"):
    new_staff = st.text_input("নতুন স্টাফের নাম", placeholder="যেমন: Md Karim Uddin")
    if st.button("স্টাফ যুক্ত করুন") and new_staff.strip():
        ns = new_staff.strip()
        if ns not in st.session_state.staff_list:
            st.session_state.staff_list.append(ns)
            st.session_state.data_version += 1
            st.rerun()

# --- Manual Editable Grid ---
st.subheader(f"১. ম্যানুয়াল এডিটযোগ্য ডেটা — {st.session_state.selected_branch}")
staff_options = sorted(
    set(st.session_state.staff_list) | set(st.session_state.editor_df["FO_Name"].dropna().astype(str))
)

column_config = {
    "FO_Code": st.column_config.TextColumn("FO Code"),
    "FO_Name": st.column_config.SelectboxColumn("Staff / FO Name", options=staff_options, required=True),
    "OTR_Prev": st.column_config.NumberColumn("OTR Prev (Base 100)", disabled=True, format="%.2f"),
    "PAR_Prev": st.column_config.NumberColumn("PAR Prev (Base 0)", disabled=True, format="%.2f"),
}
for col in NUMERIC_COLS:
    if col not in ("OTR_Prev", "PAR_Prev"):
        column_config[col] = st.column_config.NumberColumn(col, step=0.01, format="%.2f")

edited_df = st.data_editor(
    st.session_state.editor_df,
    num_rows="dynamic",
    use_container_width=True,
    column_config=column_config,
    key=f"editor_{st.session_state.data_version}",
)
st.session_state.editor_df = normalize_editor_df(edited_df)

# --- Comparison & KPIs ---
comp = compute_comparison(st.session_state.editor_df)

c1, c2, c3, c4 = st.columns(4)
m_prev, m_curr = comp["Member_Prev"].sum(), comp["Member_Curr"].sum()
b_prev, b_curr = comp["Borrower_Prev"].sum(), comp["Borrower_Curr"].sum()
s_prev, s_curr = comp["Savings_Prev"].sum(), comp["Savings_Curr"].sum()
l_prev, l_curr = comp["Loan_Prev"].sum(), comp["Loan_Curr"].sum()

c1.metric("সদস্য", f"{m_curr:,.0f}", f"{m_curr - m_prev:+.0f} ({(m_curr/m_prev*100 if m_prev else 0):.2f}%)")
c2.metric("ঋণী", f"{b_curr:,.0f}", f"{b_curr - b_prev:+.0f} ({(b_curr/b_prev*100 if b_prev else 0):.2f}%)")
c3.metric("সঞ্চয়", f"{s_curr:,.2f}", f"{s_curr - s_prev:+,.2f} ({(s_curr/s_prev*100 if s_prev else 0):.2f}%)")
c4.metric("ঋণস্থিতি", f"{l_curr:,.2f}", f"{l_curr - l_prev:+,.2f} ({(l_curr/l_prev*100 if l_prev else 0):.2f}%)")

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

styled = (
    comp[display_cols]
    .style.map(
        color_diff,
        subset=["Member_Diff", "Borrower_Diff", "Savings_Diff", "Loan_Diff", "OTR_Diff"],
    )
    .map(color_par, subset=["PAR_Diff"])
)
st.dataframe(styled, use_container_width=True)

st.subheader("৩. scikit-learn অ্যানোমালি ও প্রক্ষেপণ")
ml_df = run_sklearn_analysis(comp)
st.dataframe(ml_df, use_container_width=True)

st.subheader("৪. ভবিষ্যৎ করণীয় (LLM / AI পরামর্শ)")
st.markdown(generate_llm_advice(st.session_state.selected_branch, comp, ml_df))
