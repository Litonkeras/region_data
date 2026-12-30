import io
import os
import re
import numpy as np
import pandas as pd
import streamlit as st
from lxml import html as lh
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge

st.set_page_config(page_title="Periodical Progress AI Dashboard", layout="wide")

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


def clean_num(val):
    if val is None:
        return 0.0
    s = re.sub(r"[^\d.\-]", "", str(val))
    try:
        return float(s) if s not in ("", "-", ".") else 0.0
    except ValueError:
        return 0.0


def parse_uploaded_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()

    # 1) HTML- disguised .xls (SDI export format)
    if name.endswith(".xls") and raw.lstrip().startswith(b"<"):
        doc = lh.fromstring(raw.decode("utf-8", errors="replace"))
        tables = doc.xpath("//table")
        records = []
        for t in tables:
            for tr in t.xpath(".//tr"):
                cells = [re.sub(r"\s+", " ", td.text_content()).strip() for td in tr.xpath("./th|./td")]
                if len(cells) >= 28 and cells[0].isdigit():
                    records.append({
                        "FO_Code": cells[1],
                        "FO_Name": cells[2],
                        "Member_Prev": clean_num(cells[3]),
                        "Member_Curr": clean_num(cells[4]),
                        "Borrower_Prev": clean_num(cells[14]),
                        "Borrower_Curr": clean_num(cells[15]),
                        "Savings_Prev": clean_num(cells[7]),
                        "Savings_Curr": clean_num(cells[8]),
                        "Loan_Prev": clean_num(cells[9]),
                        "Loan_Curr": clean_num(cells[10]),
                        "OTR_Prev": 100.0,
                        "OTR_Curr": clean_num(cells[27]),
                        "PAR_Prev": 0.0,
                        "PAR_Curr": clean_num(cells[28]) if len(cells) > 28 else 0.0,
                    })
        if records:
            return pd.DataFrame(records)

    # 2) CSV / Excel
    if name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw))
    elif name.endswith((".xlsx", ".xls")):
        engine = "openpyxl" if name.endswith(".xlsx") else "xlrd"
        df = pd.read_excel(io.BytesIO(raw), engine=engine)
    elif name.endswith(".pdf"):
        import pdfplumber
        rows_txt = []
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            for p in pdf.pages:
                for tbl in p.extract_tables() or []:
                    for r in tbl:
                        cleaned = [c.strip() if c else "" for c in r]
                        if cleaned and cleaned[0].isdigit():
                            rows_txt.append(cleaned)
        if not rows_txt:
            raise ValueError("PDF থেকে টেবিল পাওয়া যায়নি; অনুগ্রহ করে ম্যানুয়ালি এডিট করুন।")
        df = pd.DataFrame(rows_txt)
    else:
        raise ValueError("অসমর্থিত ফাইল ফরম্যাট।")

    # Normalize mapped columns if present
    out = pd.DataFrame(DEFAULT_ROWS).iloc[0:0].copy()
    for _, r in df.iterrows():
        rec = {
            "FO_Code": str(r.get("FO_Code", r.get("Field officer Code", ""))),
            "FO_Name": str(r.get("FO_Name", r.get("Field officer Name", "Unknown"))),
            "Member_Prev": clean_num(r.get("Member_Prev", 0)),
            "Member_Curr": clean_num(r.get("Member_Curr", 0)),
            "Borrower_Prev": clean_num(r.get("Borrower_Prev", 0)),
            "Borrower_Curr": clean_num(r.get("Borrower_Curr", 0)),
            "Savings_Prev": clean_num(r.get("Savings_Prev", 0)),
            "Savings_Curr": clean_num(r.get("Savings_Curr", 0)),
            "Loan_Prev": clean_num(r.get("Loan_Prev", 0)),
            "Loan_Curr": clean_num(r.get("Loan_Curr", 0)),
            "OTR_Prev": clean_num(r.get("OTR_Prev", 100.0)) or 100.0,
            "OTR_Curr": clean_num(r.get("OTR_Curr", 0)),
            "PAR_Prev": clean_num(r.get("PAR_Prev", 0.0)),
            "PAR_Curr": clean_num(r.get("PAR_Curr", 0)),
        }
        out = pd.concat([out, pd.DataFrame([rec])], ignore_index=True)
    return out if not out.empty else pd.DataFrame(DEFAULT_ROWS)


def compute_comparison(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for col in NUMERIC_COLS:
        d[col] = pd.to_numeric(d[col], errors="coerce").fillna(0.0)
    d["OTR_Prev"] = 100.0
    d["PAR_Prev"] = 0.0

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

        # Simple Ridge projection for next-month OTR based on PAR & Loan_Diff
        model = Ridge(alpha=1.0)
        y_target = np.clip(res["OTR_Curr"].values - 0.15 * res["PAR_Curr"].values + 5.0, 0, 100)
        model.fit(X, y_target)
        res["Projected_Next_OTR"] = np.clip(model.predict(X), 0, 100).round(2)
    else:
        res["Anomaly_Flag"] = "পর্যাপ্ত ডেটা নেই"
        res["Projected_Next_OTR"] = res["OTR_Curr"]
    return res


def generate_llm_advice(comp: pd.DataFrame, ml_df: pd.DataFrame) -> str:
    summary_lines = []
    for _, r in comp.iterrows():
        summary_lines.append(
            f"- {r['FO_Name']} ({r['FO_Code']}): Member {r['Member_Diff']:+.0f} ({r['Member_Ach_%']:.1f}%), "
            f"Savings {r['Savings_Diff']:+,.0f}, Loan {r['Loan_Diff']:+,.0f}, "
            f"OTR {r['OTR_Curr']:.2f}% (vs 100), PAR {r['PAR_Curr']:.2f}% (vs 0)"
        )
    prompt_text = "\n".join(summary_lines)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "আপনি একজন অভিজ্ঞ মাইক্রোক্রেডিট রিজিওনাল ম্যানেজার অ্যাসিস্ট্যান্ট। বাংলায় সংক্ষিপ্ত ও কার্যকর করণীয় দিন।"},
                    {"role": "user", "content": f"অতীত-বর্তমান তুলনা:\n{prompt_text}\nভবিষ্যতে কী করণীয় তা পয়েন্টে লিখুন।"},
                ],
                temperature=0.3,
            )
            return resp.choices[0].message.content
        except Exception as e:
            fallback_note = f"(LLM API কল ব্যর্থ: {e} — নিচে অটো-অ্যানালাইসিস দেখানো হলো)\n\n"
    else:
        fallback_note = "(OPENAI_API_KEY সেট করা নেই — নিচে অটো-রুল ও ML পরামর্শ দেখানো হলো)\n\n"

    advice = [fallback_note]
    for _, r in comp.iterrows():
        flag = ml_df.loc[ml_df["FO_Code"] == r["FO_Code"], "Anomaly_Flag"].values[0]
        if r["PAR_Curr"] >= 10 or r["OTR_Curr"] < 90 or flag != "স্বাভাবিক":
            advice.append(
                f"* **{r['FO_Name']}**: PAR `{r['PAR_Curr']:.2f}%` এবং OTR `{r['OTR_Curr']:.2f}%` — "
                f"অবিলম্বে ওভারডিউ/এক্সপায়ার্ড লোন ভিজিট, কিস্তি পুনঃতফসিল যাচাই এবং নতুন ঋণ বিতরণে সতর্কতা নিন।"
            )
        elif r["Member_Diff"] < 0:
            advice.append(
                f"* **{r['FO_Name']}**: সদস্য কমেছে `{r['Member_Diff']:.0f}` — ড্রপআউট কারণ চিহ্নিত করে মাঠপর্যায়ে গ্রুপ মিটিং বাড়ান।"
            )
        else:
            advice.append(
                f"* **{r['FO_Name']}**: পারফরম্যান্স স্থিতিশীল — সঞ্চয় প্রবৃদ্ধি ও OTR ১০০% ধরে রাখুন।"
            )
    return "\n".join(advice)


if "master_df" not in st.session_state:
    st.session_state.master_df = pd.DataFrame(DEFAULT_ROWS)

st.title("📊 Periodical Progress ড্যাশবোর্ড (Excel/PDF + Manual + scikit-learn + LLM)")

uploaded = st.file_uploader(
    "ফাইল আপলোড করুন (.xls / HTML-xls / .xlsx / .csv / .pdf)",
    type=["xls", "xlsx", "csv", "pdf"],
)
if uploaded is not None:
    if st.button("আপলোড করা ফাইল থেকে ডেটা লোড করুন"):
        try:
            st.session_state.master_df = parse_uploaded_file(uploaded)
            st.success("ফাইল সফলভাবে লোড হয়েছে।")
        except Exception as e:
            st.error(f"লোড করতে সমস্যা হয়েছে: {e}")

st.subheader("১. ম্যানুয়াল এডিটযোগ্য ডেটা ইনপুট (প্রতিটি সেল পরিবর্তনযোগ্য)")
edited_df = st.data_editor(
    st.session_state.master_df,
    num_rows="dynamic",
    use_container_width=True,
    key="editor",
)
st.session_state.master_df = edited_df

comp = compute_comparison(edited_df)

# Branch KPI cards
c1, c2, c3, c4 = st.columns(4)
m_prev, m_curr = comp["Member_Prev"].sum(), comp["Member_Curr"].sum()
b_prev, b_curr = comp["Borrower_Prev"].sum(), comp["Borrower_Curr"].sum()
s_prev, s_curr = comp["Savings_Prev"].sum(), comp["Savings_Curr"].sum()
l_prev, l_curr = comp["Loan_Prev"].sum(), comp["Loan_Curr"].sum()

c1.metric("সদস্য (বর্তমান)", f"{m_curr:,.0f}", f"{m_curr - m_prev:+.0f} ({(m_curr/m_prev*100 if m_prev else 0):.2f}%)")
c2.metric("ঋণী (বর্তমান)", f"{b_curr:,.0f}", f"{b_curr - b_prev:+.0f} ({(b_curr/b_prev*100 if b_prev else 0):.2f}%)")
c3.metric("সঞ্চয় (বর্তমান)", f"{s_curr:,.2f}", f"{s_curr - s_prev:+,.2f} ({(s_curr/s_prev*100 if s_prev else 0):.2f}%)")
c4.metric("ঋণস্থিতি (বর্তমান)", f"{l_curr:,.2f}", f"{l_curr - l_prev:+,.2f} ({(l_curr/l_prev*100 if l_prev else 0):.2f}%)")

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

def color_diff(val):
    if isinstance(val, (int, float)) and not np.isnan(val):
        if val > 0:
            return "background-color: #dcfce7; color: #166534;"
        if val < 0:
            return "background-color: #fee2e2; color: #991b1b;"
    return ""

styled = comp[display_cols].style.applymap(
    color_diff,
    subset=["Member_Diff", "Borrower_Diff", "Savings_Diff", "Loan_Diff", "OTR_Diff"],
)
st.dataframe(styled, use_container_width=True)

st.subheader("৩. scikit-learn অ্যানোমালি ও প্রক্ষেপণ")
ml_df = run_sklearn_analysis(comp)
st.dataframe(ml_df, use_container_width=True)

st.subheader("৪. ভবিষ্যৎ করণীয় (LLM / AI পরামর্শ)")
st.markdown(generate_llm_advice(comp, ml_df))
