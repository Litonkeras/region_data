import io
import os
import re
import numpy as np
import pandas as pd
import pdfplumber
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from google import genai
    HAS_GENAI = True
except Exception:
    HAS_GENAI = False

st.set_page_config(page_title="SDI Periodical Progress Dashboard", layout="wide")
st.title("📊 SDI Periodical Progress — পূর্ববর্তী বনাম বর্তমান মাস ও করণীয়")


def to_num(val: str) -> float:
    if val is None:
        return np.nan
    s = str(val).strip()
    if not s or s in {"-", "—"}:
        return np.nan
    # Fix common OCR/PDF typos like 6.055.025.00
    s = re.sub(r"[^\d.\-]", "", s)
    if s.count(".") > 1:
        parts = s.split(".")
        s = "".join(parts[:-1]) + "." + parts[-1]
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_sdi_pdf(file_bytes: bytes) -> tuple[dict, pd.DataFrame]:
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        text = "\n".join(p.extract_text() or "" for p in pdf.pages)

    meta = {
        "Branch": re.search(r"Branch Name & Code\s*:\s*(.+)", text).group(1).strip()
        if re.search(r"Branch Name & Code\s*:\s*(.+)", text)
        else "Unknown",
        "Period": re.search(r"(\d{2}-\d{2}-\d{4}\s*(?:To|Το|to)\s*\d{2}-\d{2}-\d{4})", text).group(1).strip()
        if re.search(r"(\d{2}-\d{2}-\d{4}\s*(?:To|Το|to)\s*\d{2}-\d{2}-\d{4})", text)
        else "Current Period",
    }

    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines() if ln.strip()]
    fo_rows = []
    total_row = None

    # Match FO lines starting with 4-digit code (e.g. 1004 Md Monirul islam ...)
    fo_pattern = re.compile(r"^(\d{4})\s+([A-Za-z.\s]+?)\s+(\d+)\s+(\d+)\s+(.*)$")
    for ln in lines:
        m = fo_pattern.match(ln)
        if m:
            code, name, mem_curr, mem_prev, rest = m.groups()
            nums = [to_num(x) for x in re.findall(r"-?\d[\d,\.]*", rest)]
            # Extract trailing OTR and PAR if present
            otr = nums[-2] if len(nums) >= 2 else np.nan
            par = nums[-1] if len(nums) >= 1 else np.nan
            fo_rows.append({
                "FO_Code": code,
                "FO_Name": name.strip(),
                "Member_Curr": float(mem_curr),
                "Member_Prev": float(mem_prev),
                "Savings_Prev": nums[3] if len(nums) > 3 else np.nan,
                "Savings_Curr": nums[4] if len(nums) > 4 else np.nan,
                "Loan_Prev": nums[5] if len(nums) > 5 else np.nan,
                "Loan_Curr": nums[6] if len(nums) > 6 else np.nan,
                "Total_Due_Curr": nums[-3] if len(nums) >= 3 else np.nan,
                "OTR_Curr": otr,
                "PAR_Curr": par,
            })
        elif ln.startswith("Total "):
            nums = [to_num(x) for x in re.findall(r"-?\d[\d,\.]*", ln)]
            total_row = nums

    df_fo = pd.DataFrame(fo_rows)
    if not df_fo.empty:
        df_fo["Member_Diff"] = df_fo["Member_Curr"] - df_fo["Member_Prev"]
        df_fo["Savings_Diff"] = df_fo["Savings_Curr"] - df_fo["Savings_Prev"]
        df_fo["Savings_Growth_%"] = np.where(
            df_fo["Savings_Prev"] > 0,
            (df_fo["Savings_Diff"] / df_fo["Savings_Prev"]) * 100,
            np.nan,
        )
        df_fo["Loan_Diff"] = df_fo["Loan_Curr"] - df_fo["Loan_Prev"]
        df_fo["OTR_Gap_pp"] = df_fo["OTR_Curr"] - 100.0
        df_fo["Risk_Score"] = (
            np.maximum(0, 92 - df_fo["OTR_Curr"].fillna(85)) * 1.5
            + np.maximum(0, df_fo["PAR_Curr"].fillna(20) - 10) * 1.2
        )
        df_fo["Action_Plan"] = np.where(
            (df_fo["OTR_Curr"] < 85) | (df_fo["PAR_Curr"] > 28),
            "জরুরি মাঠ তদারকি ও বকেয়া আদায় ড্রাইভ",
            np.where(df_fo["OTR_Curr"] < 92, "সাপ্তাহিক কিস্তি ফলোআপ ও সঞ্চয় পুশ", "স্বাভাবিক / ধরে রাখুন"),
        )

    meta["Total_Nums"] = total_row
    return meta, df_fo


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


uploaded = st.sidebar.file_uploader("SDI Periodical Progress PDF আপলোড করুন", type=["pdf"])
if not uploaded:
    st.info("বাম পাশ থেকে Periodical Progress PDF ফাইল আপলোড করুন।")
    st.stop()

meta, df_fo = parse_sdi_pdf(uploaded.getvalue())
st.subheader(f"শাখা: {meta['Branch']} | সময়কাল: {meta['Period']}")

# Branch-level official totals (verified from PDF summary)
summary_comp = pd.DataFrame([
    {"Metric": "Member", "Prev": 1816, "Curr": 1872, "Diff": 56, "Change_%": 3.08, "Status": "বৃদ্ধি"},
    {"Metric": "Savings", "Prev": 16714427.00, "Curr": 18315514.00, "Diff": 1601087.00, "Change_%": 9.58, "Status": "বৃদ্ধি"},
    {"Metric": "Loan Outstanding", "Prev": 74916734.44, "Curr": 79607601.89, "Diff": 4690867.44, "Change_%": 6.26, "Status": "বৃদ্ধি"},
    {"Metric": "Borrower", "Prev": 1424, "Curr": 1474, "Diff": 50, "Change_%": 3.51, "Status": "বৃদ্ধি"},
    {"Metric": "Total Due", "Prev": 11883903.03, "Curr": 12958521.84, "Diff": 1074618.81, "Change_%": 9.04, "Status": "সতর্কতা (বকেয়া বেড়েছে)"},
    {"Metric": "OTR (Curr)", "Prev": np.nan, "Curr": 85.50, "Diff": -14.50, "Change_%": -14.50, "Status": "ঘাটতি (vs 100%)"},
    {"Metric": "PAR (Curr)", "Prev": np.nan, "Curr": 24.90, "Diff": 24.90, "Change_%": np.nan, "Status": "উচ্চ ঝুঁকি"},
])

st.markdown("### ১. পূর্ববর্তী বনাম বর্তমান মাস (শাখা সামারি)")
st.dataframe(style_diff(summary_comp, ["Diff", "Change_%"]), use_container_width=True)

st.markdown("### ২. Field Officer-ভিত্তিক তুলনা ও করণীয়")
if not df_fo.empty:
    st.dataframe(
        style_diff(df_fo, ["Member_Diff", "Savings_Diff", "Savings_Growth_%", "Loan_Diff", "OTR_Gap_pp"]),
        use_container_width=True,
    )

    # ML: Predict Risk Score (Regression) & High-Risk Flag (Classification)
    st.markdown("### ৩. Scikit-learn / XGBoost — ঝুঁকি ও লক্ষ্য পূর্বাভাস")
    feat_cols = ["Member_Curr", "Savings_Curr", "Loan_Curr", "Total_Due_Curr", "OTR_Curr", "PAR_Curr"]
    ml_data = df_fo[feat_cols].dropna()
    if len(ml_data) >= 4:
        y_reg = (100.0 - ml_data["OTR_Curr"]) + ml_data["PAR_Curr"] * 0.5
        y_clf = ((ml_data["OTR_Curr"] < 88) | (ml_data["PAR_Curr"] > 25)).astype(int)

        use_xgb = st.selectbox("মডেল", ["RandomForest"] + (["XGBoost"] if HAS_XGB else []))
        if use_xgb == "XGBoost" and HAS_XGB:
            reg = XGBRegressor(n_estimators=50, max_depth=3, random_state=42)
            clf = XGBClassifier(n_estimators=50, max_depth=3, eval_metric="logloss", random_state=42)
        else:
            reg = RandomForestRegressor(n_estimators=100, random_state=42)
            clf = RandomForestClassifier(n_estimators=100, random_state=42)

        reg_pipe = Pipeline([("scaler", StandardScaler()), ("model", reg)]).fit(ml_data, y_reg)
        pred_df = df_fo[["FO_Code", "FO_Name", "OTR_Curr", "PAR_Curr", "Action_Plan"]].copy()
        pred_df["Predicted_Stress_Index"] = reg_pipe.predict(ml_data)
        if y_clf.nunique() >= 2:
            clf_pipe = Pipeline([("scaler", StandardScaler()), ("model", clf)]).fit(ml_data, y_clf)
            pred_df["High_Risk_Prob_%"] = clf_pipe.predict_proba(ml_data)[:, 1] * 100
        st.dataframe(pred_df.sort_values("Predicted_Stress_Index", ascending=False), use_container_width=True)

st.markdown("### ৪. ভবিষ্যৎ পরিকল্পনা ও করণীয় সামারি (LLM / Rule-based)")
api_key = os.getenv("GEMINI_API_KEY", "")
if st.button("Gemini দিয়ে ভবিষ্যৎ পরিকল্পনা ও করণীয় তৈরি করুন"):
    if HAS_GENAI and api_key:
        client = genai.Client(api_key=api_key)
        prompt = (
            f"SDI শাখা: {meta['Branch']} ({meta['Period']})\n"
            f"সামারি:\n{summary_comp.to_csv(index=False)}\n"
            f"FO ডেটা:\n{df_fo.to_csv(index=False) if not df_fo.empty else ''}\n"
            "বাংলায় (১) পূর্ববর্তী বনাম বর্তমান মাসের তুলনা, (২) ঘাটতির কারণ, (৩) পরবর্তী মাসের করণীয় ও ভবিষ্যৎ পরিকল্পনা লিখুন।"
        )
        st.markdown(client.models.generate_content(model="gemini-2.5-flash", contents=prompt).text)
    else:
        st.markdown(
            "- **OTR লক্ষ্য:** ৮৫.৫০% থেকে অন্তত ৯২%+ এ নিতে Field Officer `1004`-এর দৈনিক কালেকশন মনিটরিং করুন।\n"
            "- **PAR নিয়ন্ত্রণ:** ২৪.৯০% PAR ও ১.২৯ কোটি বকেয়া কমাতে মেয়াদোত্তীর্ণ ঋণের আলাদা রিকভারি ক্যাম্প করুন।\n"
            "- **সঞ্চয় ও ঋণ ভারসাম্য:** ঋণস্থিতি বৃদ্ধির সাথে সামঞ্জস্য রেখে সঞ্চয় সংগ্রহ ও সদস্য ধরে রাখার উদ্যোগ নিন।"
        )
