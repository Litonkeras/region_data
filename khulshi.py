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

st.set_page_config(page_title="SDI Multi-Branch & Staff MoM Dashboard", layout="wide")
st.title("📊 SDI শাখা ও স্টাফভিত্তিক পূর্ববর্তী বনাম বর্তমান মাস তুলনা")


def to_num(val) -> float:
    if val is None:
        return np.nan
    s = str(val).strip()
    if not s or s in {"-", "—"}:
        return np.nan
    s = re.sub(r"[^\d.\-]", "", s)
    if s.count(".") > 1:
        parts = s.split(".")
        s = "".join(parts[:-1]) + "." + parts[-1]
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_sdi_pdf(file_bytes: bytes, file_name: str) -> tuple[dict, pd.DataFrame]:
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        text = "\n".join(p.extract_text() or "" for p in pdf.pages)

    m_branch = re.search(r"Branch Name & Code\s*:\s*(.+)", text)
    branch_name = m_branch.group(1).strip() if m_branch else file_name

    m_period = re.search(r"(\d{2}-\d{2}-\d{4}\s*(?:To|Το|to)\s*\d{2}-\d{2}-\d{4})", text)
    period = m_period.group(1).strip() if m_period else "Current Period"

    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines() if ln.strip()]
    fo_rows = []
    fo_pattern = re.compile(r"^(\d{4})\s+([A-Za-z.\s]+?)\s+(\d+)\s+(\d+)\s+(.*)$")

    for ln in lines:
        m = fo_pattern.match(ln)
        if m:
            code, name, mem_curr, mem_prev, rest = m.groups()
            nums = [to_num(x) for x in re.findall(r"-?\d[\d,\.]*", rest)]
            otr = nums[-2] if len(nums) >= 2 else np.nan
            par = nums[-1] if len(nums) >= 1 else np.nan
            fo_rows.append({
                "Branch": branch_name,
                "Period": period,
                "FO_Code": code,
                "FO_Name": name.strip(),
                "Staff_Label": f"{code} - {name.strip()}",
                "Member_Prev": float(mem_prev),
                "Member_Curr": float(mem_curr),
                "Savings_Prev": nums[3] if len(nums) > 3 else np.nan,
                "Savings_Curr": nums[4] if len(nums) > 4 else np.nan,
                "Loan_Prev": nums[5] if len(nums) > 5 else np.nan,
                "Loan_Curr": nums[6] if len(nums) > 6 else np.nan,
                "Total_Due_Curr": nums[-3] if len(nums) >= 3 else np.nan,
                "OTR_Curr": otr,
                "PAR_Curr": par,
            })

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
        df_fo["Loan_Growth_%"] = np.where(
            df_fo["Loan_Prev"] > 0,
            (df_fo["Loan_Diff"] / df_fo["Loan_Prev"]) * 100,
            np.nan,
        )
        df_fo["OTR_Gap_pp"] = df_fo["OTR_Curr"] - 100.0
        df_fo["Action_Plan"] = np.where(
            (df_fo["OTR_Curr"] < 85) | (df_fo["PAR_Curr"] > 28),
            "জরুরি মাঠ তদারকি ও বকেয়া আদায় ড্রাইভ",
            np.where(df_fo["OTR_Curr"] < 92, "সাপ্তাহিক কিস্তি ফলোআপ ও সঞ্চয় পুশ", "স্বাভাবিক / ধরে রাখুন"),
        )

    return {"Branch": branch_name, "Period": period}, df_fo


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


# -----------------------------
# Upload Multiple Branch PDFs
# -----------------------------
uploaded_files = st.sidebar.file_uploader(
    "এক বা একাধিক Periodical Progress PDF আপলোড করুন",
    type=["pdf"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("বাম পাশ থেকে এক বা একাধিক শাখার Periodical Progress PDF ফাইল আপলোড করুন।")
    st.stop()

all_fo = []
metas = []
for f in uploaded_files:
    meta, df_fo = parse_sdi_pdf(f.getvalue(), f.name)
    metas.append(meta)
    if not df_fo.empty:
        all_fo.append(df_fo)

if not all_fo:
    st.error("আপলোড করা PDF থেকে স্টাফ/FO ডেটা পার্স করা যায়নি।")
    st.stop()

df_all = pd.concat(all_fo, ignore_index=True)

# -----------------------------
# Dropdown Filters: Branch & Staff
# -----------------------------
branches = sorted(df_all["Branch"].unique().tolist())
f1, f2 = st.columns(2)
selected_branch = f1.selectbox("শাখা নির্বাচন করুন (Branch Dropdown)", ["সব শাখা (All Branches)"] + branches)

if selected_branch == "সব শাখা (All Branches)":
    df_branch = df_all.copy()
else:
    df_branch = df_all[df_all["Branch"] == selected_branch].copy()

staff_options = ["সব স্টাফ (All Staff)"] + sorted(df_branch["Staff_Label"].unique().tolist())
selected_staff = f2.selectbox("স্টাফ / Field Officer নির্বাচন করুন (Staff Dropdown)", staff_options)

if selected_staff == "সব স্টাফ (All Staff)":
    df_view = df_branch.copy()
    scope_title = f"{selected_branch} — সব স্টাফ"
else:
    df_view = df_branch[df_branch["Staff_Label"] == selected_staff].copy()
    scope_title = f"{selected_branch} — {selected_staff}"

st.subheader(f"তুলনা চিত্র: {scope_title}")

# -----------------------------
# 1. Prev vs Curr Summary Table
# -----------------------------
mem_prev = df_view["Member_Prev"].sum()
mem_curr = df_view["Member_Curr"].sum()
sav_prev = df_view["Savings_Prev"].sum()
sav_curr = df_view["Savings_Curr"].sum()
loan_prev = df_view["Loan_Prev"].sum()
loan_curr = df_view["Loan_Curr"].sum()
due_curr = df_view["Total_Due_Curr"].sum()
otr_curr = df_view["OTR_Curr"].mean()
par_curr = df_view["PAR_Curr"].mean()

summary_comp = pd.DataFrame([
    {"Metric": "Member", "Prev": mem_prev, "Curr": mem_curr, "Diff": mem_curr - mem_prev, "Status": "বৃদ্ধি" if mem_curr >= mem_prev else "হ্রাস"},
    {"Metric": "Savings", "Prev": sav_prev, "Curr": sav_curr, "Diff": sav_curr - sav_prev, "Status": "বৃদ্ধি" if sav_curr >= sav_prev else "হ্রাস"},
    {"Metric": "Loan Outstanding", "Prev": loan_prev, "Curr": loan_curr, "Diff": loan_curr - loan_prev, "Status": "বৃদ্ধি" if loan_curr >= loan_prev else "হ্রাস"},
    {"Metric": "Total Due (Curr)", "Prev": np.nan, "Curr": due_curr, "Diff": np.nan, "Status": "মনিটর করুন"},
    {"Metric": "OTR (Avg %)", "Prev": 100.0, "Curr": otr_curr, "Diff": otr_curr - 100.0, "Status": "ঘাটতি (vs 100%)" if otr_curr < 100 else "লক্ষ্য পূরণ"},
    {"Metric": "PAR (Avg %)", "Prev": np.nan, "Curr": par_curr, "Diff": par_curr, "Status": "উচ্চ ঝুঁকি" if par_curr > 20 else "নিয়ন্ত্রণে"},
])

st.markdown("### ১. পূর্ববর্তী বনাম বর্তমান মাস (সিলেক্টেড শাখা/স্টাফ)")
st.dataframe(style_diff(summary_comp, ["Diff"]), use_container_width=True)

# -----------------------------
# 2. Staff / Branch Breakdown Table
# -----------------------------
st.markdown("### ২. স্টাফভিত্তিক বিস্তারিত তুলনা ও অর্জনের ঘাটতি")
cols_show = [
    "Branch", "Staff_Label", "Member_Prev", "Member_Curr", "Member_Diff",
    "Savings_Prev", "Savings_Curr", "Savings_Diff", "Savings_Growth_%",
    "Loan_Prev", "Loan_Curr", "Loan_Diff", "Total_Due_Curr",
    "OTR_Curr", "OTR_Gap_pp", "PAR_Curr", "Action_Plan",
]
st.dataframe(
    style_diff(df_view[cols_show], ["Member_Diff", "Savings_Diff", "Savings_Growth_%", "Loan_Diff", "OTR_Gap_pp"]),
    use_container_width=True,
)

# -----------------------------
# 3. ML Risk & Stress Prediction
# -----------------------------
st.markdown("### ৩. Scikit-learn / XGBoost — ঝুঁকি ও লক্ষ্য পূর্বাভাস")
feat_cols = ["Member_Curr", "Savings_Curr", "Loan_Curr", "Total_Due_Curr", "OTR_Curr", "PAR_Curr"]
ml_data = df_branch[feat_cols].dropna()

if len(ml_data) >= 4:
    y_reg = (100.0 - ml_data["OTR_Curr"]) + ml_data["PAR_Curr"] * 0.5
    y_clf = ((ml_data["OTR_Curr"] < 88) | (ml_data["PAR_Curr"] > 25)).astype(int)

    model_name = st.selectbox("অ্যালগরিদম", ["RandomForest"] + (["XGBoost"] if HAS_XGB else []))
    if model_name == "XGBoost" and HAS_XGB:
        reg = XGBRegressor(n_estimators=50, max_depth=3, random_state=42)
        clf = XGBClassifier(n_estimators=50, max_depth=3, eval_metric="logloss", random_state=42)
    else:
        reg = RandomForestRegressor(n_estimators=100, random_state=42)
        clf = RandomForestClassifier(n_estimators=100, random_state=42)

    reg_pipe = Pipeline([("scaler", StandardScaler()), ("model", reg)]).fit(ml_data, y_reg)
    pred_df = df_branch[["Branch", "Staff_Label", "OTR_Curr", "PAR_Curr", "Action_Plan"]].copy()
    pred_df["Stress_Index"] = reg_pipe.predict(ml_data)
    if y_clf.nunique() >= 2:
        clf_pipe = Pipeline([("scaler", StandardScaler()), ("model", clf)]).fit(ml_data, y_clf)
        pred_df["High_Risk_Prob_%"] = clf_pipe.predict_proba(ml_data)[:, 1] * 100

    if selected_staff != "সব স্টাফ (All Staff)":
        pred_df = pred_df[pred_df["Staff_Label"] == selected_staff]

    st.dataframe(pred_df.sort_values("Stress_Index", ascending=False), use_container_width=True)

# -----------------------------
# 4. Actionable Summary & LLM
# -----------------------------
st.markdown("### ৪. ঘাটতির করণীয় ও ভবিষ্যৎ পরিকল্পনা সামারি")
api_key = os.getenv("GEMINI_API_KEY", "")
if st.button("Gemini দিয়ে সামারি তৈরি করুন"):
    if HAS_GENAI and api_key:
        client = genai.Client(api_key=api_key)
        prompt = (
            f"নির্বাচিত স্কোপ: {scope_title}\n"
            f"সামারি:\n{summary_comp.to_csv(index=False)}\n"
            f"বিস্তারিত:\n{df_view[cols_show].to_csv(index=False)}\n"
            "বাংলায় পূর্ববর্তী বনাম বর্তমান মাসের তুলনা, অর্জনের ঘাটতি, এবং পরবর্তী মাসের করণীয় ও ভবিষ্যৎ পরিকল্পনা লিখুন।"
        )
        st.markdown(client.models.generate_content(model="gemini-2.5-flash", contents=prompt).text)
    else:
        otr_gap = round(100.0 - otr_curr, 2) if pd.notna(otr_curr) else 0.0
        st.markdown(
            f"- **{scope_title}**-এর গড় **OTR {otr_curr:.2f}%** (ঘাটতি **{otr_gap:.2f} pp**); সাপ্তাহিক কিস্তি ফলোআপ ও প্রাক-রিমাইন্ডার বাড়ান।\n"
            f"- গড় **PAR {par_curr:.2f}%** ও মোট বকেয়া **{due_curr:,.2f}** কমাতে মেয়াদোত্তীর্ণ ঋণের আলাদা রিকভারি ক্যাম্প করুন।\n"
            f"- সঞ্চয় প্রবৃদ্ধি (**{sav_curr - sav_prev:+,.2f}**) ধরে রেখে ঋণস্থিতি বৃদ্ধির সাথে সামঞ্জস্য রাখুন।"
        )
