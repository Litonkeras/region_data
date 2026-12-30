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
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip()
    if not s or s in {"-", "—", "nan", "None"}:
        return np.nan
    s = re.sub(r"[^\d.\-]", "", s)
    if s.count(".") > 1:
        parts = s.split(".")
        s = "".join(parts[:-1]) + "." + parts[-1]
    try:
        return float(s)
    except ValueError:
        return np.nan


def find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    norm_map = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in df.columns}
    for cand in candidates:
        key = re.sub(r"[^a-z0-9]", "", cand.lower())
        if key in norm_map:
            return norm_map[key]
    for k, orig in norm_map.items():
        if any(re.sub(r"[^a-z0-9]", "", cand.lower()) in k for cand in candidates):
            return orig
    return None


def parse_sdi_pdf(file_bytes: bytes, file_name: str) -> tuple[dict, pd.DataFrame]:
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        text = "\n".join(p.extract_text() or "" for p in pdf.pages)

    m_branch = re.search(r"Branch Name & Code\s*:\s*(.+)", text)
    branch_name = m_branch.group(1).strip() if m_branch else file_name

    m_period = re.search(r"(\d{2}-\d{2}-\d{4}\s*(?:To|Το|to)\s*\d{2}-\d{2}-\d{4})", text)
    period = m_period.group(1).strip() if m_period else "Current Period"

    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines() if ln.strip()]
    fo_rows = []

    # Flexible match for SL. No., Field officer Code, Field officer Name, Member Curr/Prev, and numeric columns
    fo_pattern = re.compile(
        r"^(?:\d+\s+)?(\d{3,6})\s+(.+?)\s+(\d+)\s+(\d+)\s+(-?\d[\d,\.\s-]*)$"
    )

    for ln in lines:
        if ln.lower().startswith(("total", "changes", "sl. no", "periodical")):
            continue
        m = fo_pattern.match(ln)
        if m:
            code, name, mem_curr, mem_prev, rest = m.groups()
            clean_name = re.sub(r"\s+", " ", name).strip(" -|")
            if not clean_name or re.fullmatch(r"[\d\W]+", clean_name):
                continue

            nums = [to_num(x) for x in re.findall(r"-?\d[\d,\.]*", rest)]
            nums = [x for x in nums if not np.isnan(x)]
            if len(nums) < 4:
                continue

            otr = nums[-2] if len(nums) >= 2 else np.nan
            par = nums[-1] if len(nums) >= 1 else np.nan

            fo_rows.append({
                "Branch": branch_name,
                "Period": period,
                "FO_Code": code,
                "Field Officer Name": clean_name,
                "Staff_Label": f"{code} - {clean_name}",
                "Member_Prev": float(mem_prev),
                "Member_Curr": float(mem_curr),
                "Savings_Prev": nums[2] if len(nums) > 2 else np.nan,
                "Savings_Curr": nums[3] if len(nums) > 3 else np.nan,
                "Loan_Prev": nums[4] if len(nums) > 4 else np.nan,
                "Loan_Curr": nums[5] if len(nums) > 5 else np.nan,
                "Total_Due_Curr": nums[-3] if len(nums) >= 3 else np.nan,
                "OTR_Curr": otr,
                "PAR_Curr": par,
            })

    df_fo = pd.DataFrame(fo_rows)
    return {"Branch": branch_name, "Period": period}, df_fo


def parse_tabular_file(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    if file_name.lower().endswith(".csv"):
        df = pd.read_csv(io.BytesIO(file_bytes))
    else:
        xl = pd.ExcelFile(io.BytesIO(file_bytes))
        df = xl.parse(xl.sheet_names[0])

    df.columns = [str(c).strip() for c in df.columns]
    col_branch = find_col(df, ["branch", "branchname"])
    col_code = find_col(df, ["fieldofficercode", "focode", "code"])
    col_name = find_col(df, ["fieldofficername", "fieldofficernam", "officername", "staffname", "name"])
    col_mem_prev = find_col(df, ["memberprev", "prevmember", "memberprevious"])
    col_mem_curr = find_col(df, ["membercurr", "currmember", "membercurrent", "member"])
    col_sav_prev = find_col(df, ["savingsprev", "prevsavings", "savingsprevious"])
    col_sav_curr = find_col(df, ["savingscurr", "currsavings", "savingscurrent", "savings"])
    col_loan_prev = find_col(df, ["loanprev", "prevloan", "loanprevious"])
    col_loan_curr = find_col(df, ["loancurr", "outstandingcurrent", "loanoutstanding", "loan"])
    col_due = find_col(df, ["totalduecurrent", "totaldue", "due"])
    col_otr = find_col(df, ["otrcurr", "otr"])
    col_par = find_col(df, ["parcurr", "par"])

    out = pd.DataFrame({
        "Branch": df[col_branch].astype(str).str.strip() if col_branch else file_name,
        "Period": "Uploaded Tabular",
        "FO_Code": df[col_code].astype(str).str.strip() if col_code else "",
        "Field Officer Name": df[col_name].astype(str).str.strip() if col_name else "Unknown",
        "Member_Prev": df[col_mem_prev].map(to_num) if col_mem_prev else np.nan,
        "Member_Curr": df[col_mem_curr].map(to_num) if col_mem_curr else np.nan,
        "Savings_Prev": df[col_sav_prev].map(to_num) if col_sav_prev else np.nan,
        "Savings_Curr": df[col_sav_curr].map(to_num) if col_sav_curr else np.nan,
        "Loan_Prev": df[col_loan_prev].map(to_num) if col_loan_prev else np.nan,
        "Loan_Curr": df[col_loan_curr].map(to_num) if col_loan_curr else np.nan,
        "Total_Due_Curr": df[col_due].map(to_num) if col_due else np.nan,
        "OTR_Curr": df[col_otr].map(to_num) if col_otr else np.nan,
        "PAR_Curr": df[col_par].map(to_num) if col_par else np.nan,
    })
    out["Staff_Label"] = np.where(
        out["FO_Code"].str.len() > 0,
        out["FO_Code"] + " - " + out["Field Officer Name"],
        out["Field Officer Name"],
    )
    return out


def enrich_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Member_Diff"] = df["Member_Curr"] - df["Member_Prev"]
    df["Savings_Diff"] = df["Savings_Curr"] - df["Savings_Prev"]
    df["Savings_Growth_%"] = np.where(
        df["Savings_Prev"] > 0,
        (df["Savings_Diff"] / df["Savings_Prev"]) * 100,
        np.nan,
    )
    df["Loan_Diff"] = df["Loan_Curr"] - df["Loan_Prev"]
    df["Loan_Growth_%"] = np.where(
        df["Loan_Prev"] > 0,
        (df["Loan_Diff"] / df["Loan_Prev"]) * 100,
        np.nan,
    )
    df["OTR_Gap_pp"] = df["OTR_Curr"] - 100.0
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


# -----------------------------
# Upload Files
# -----------------------------
uploaded_files = st.sidebar.file_uploader(
    "এক বা একাধিক PDF / Excel / CSV ফাইল আপলোড করুন",
    type=["pdf", "xlsx", "xls", "csv"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("বাম পাশ থেকে এক বা একাধিক শাখার Periodical Progress PDF, Excel বা CSV আপলোড করুন।")
    st.stop()

frames = []
for f in uploaded_files:
    raw = f.getvalue()
    if f.name.lower().endswith(".pdf"):
        _, df_fo = parse_sdi_pdf(raw, f.name)
    else:
        df_fo = parse_tabular_file(raw, f.name)
    if not df_fo.empty:
        frames.append(df_fo)

if not frames:
    st.error("আপলোড করা ফাইল থেকে Field Officer ডেটা পার্স করা যায়নি।")
    st.stop()

df_all = enrich_metrics(pd.concat(frames, ignore_index=True))

# -----------------------------
# Dropdown Filters: Branch & Field Officer Name
# -----------------------------
branches = sorted(df_all["Branch"].dropna().unique().tolist())
f1, f2 = st.columns(2)
selected_branch = f1.selectbox("শাখা নির্বাচন করুন (Branch)", ["সব শাখা (All Branches)"] + branches)

df_branch = df_all if selected_branch == "সব শাখা (All Branches)" else df_all[df_all["Branch"] == selected_branch]

staff_names = ["সব স্টাফ (All Staff)"] + sorted(df_branch["Field Officer Name"].dropna().unique().tolist())
selected_staff_name = f2.selectbox("Field Officer Name নির্বাচন করুন", staff_names)

if selected_staff_name == "সব স্টাফ (All Staff)":
    df_view = df_branch.copy()
    scope_title = f"{selected_branch} — সব স্টাফ"
else:
    df_view = df_branch[df_branch["Field Officer Name"] == selected_staff_name].copy()
    scope_title = f"{selected_branch} — {selected_staff_name}"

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
# 2. Staff Breakdown Table
# -----------------------------
st.markdown("### ২. Field Officer Name অনুযায়ী বিস্তারিত তুলনা")
cols_show = [
    "Branch", "FO_Code", "Field Officer Name",
    "Member_Prev", "Member_Curr", "Member_Diff",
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
    pred_df = df_branch.loc[ml_data.index, ["Branch", "FO_Code", "Field Officer Name", "OTR_Curr", "PAR_Curr", "Action_Plan"]].copy()
    pred_df["Stress_Index"] = reg_pipe.predict(ml_data)
    if y_clf.nunique() >= 2:
        clf_pipe = Pipeline([("scaler", StandardScaler()), ("model", clf)]).fit(ml_data, y_clf)
        pred_df["High_Risk_Prob_%"] = clf_pipe.predict_proba(ml_data)[:, 1] * 100

    if selected_staff_name != "সব স্টাফ (All Staff)":
        pred_df = pred_df[pred_df["Field Officer Name"] == selected_staff_name]

    st.dataframe(pred_df.sort_values("Stress_Index", ascending=False), use_container_width=True)

# -----------------------------
# 4. Summary & LLM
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
