import io
import os
import re
import numpy as np
import pandas as pd
import pdfplumber
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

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

st.set_page_config(
    page_title="MoM Target & ML Dashboard",
    layout="wide",
)

st.title("📊 মাসিক তুলনা, অর্জনের হার ও ML ড্যাশবোর্ড")
st.caption("Excel, CSV ও PDF আপলোড করে পূর্ববর্তী মাসের তুলনা, Achievement %, Scikit-learn/XGBoost পূর্বাভাস এবং LLM সামারি দেখুন।")


# -----------------------------
# Helper: File Parsing
# -----------------------------
def extract_tables_from_pdf(file_bytes: bytes) -> pd.DataFrame:
    rows = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables() or []
            for tbl in tables:
                for r in tbl:
                    cleaned = [c.strip() if isinstance(c, str) else "" for c in r]
                    if any(cleaned):
                        rows.append(cleaned)
    if not rows:
        return pd.DataFrame()

    max_len = max(len(r) for r in rows)
    padded = [r + [""] * (max_len - len(r)) for r in rows]
    header = padded[0]
    header = [h if h else f"col_{i+1}" for i, h in enumerate(header)]
    df = pd.DataFrame(padded[1:], columns=header)
    return df


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()

    if name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(raw))
    if name.endswith((".xlsx", ".xls")):
        xl = pd.ExcelFile(io.BytesIO(raw))
        sheet = st.sidebar.selectbox("Excel Sheet নির্বাচন করুন", xl.sheet_names)
        return xl.parse(sheet)
    if name.endswith(".pdf"):
        df = extract_tables_from_pdf(raw)
        if df.empty:
            st.warning("PDF-এ স্ট্রাকচার্ড টেবিল পাওয়া যায়নি। নিচে raw text দেখানো হলো।")
            with pdfplumber.open(io.BytesIO(raw)) as pdf:
                text = "\n".join(p.extract_text() or "" for p in pdf.pages)
            st.text_area("PDF Text", text, height=220)
        return df
    return pd.DataFrame()


def clean_numeric_series(s: pd.Series) -> pd.Series:
    cleaned = (
        s.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.replace(r"[^\d\.\-]", "", regex=True)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def style_variance_table(df: pd.DataFrame, diff_cols: list[str]):
    def color_val(val):
        if pd.isna(val):
            return ""
        try:
            v = float(val)
        except Exception:
            return ""
        if v > 0:
            return "background-color: #dcfce7; color: #166534; font-weight: 600;"
        if v < 0:
            return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"
        return ""

    styled = df.style.format(
        {
            "Prev_Target": "{:,.2f}",
            "Prev_Actual": "{:,.2f}",
            "Prev_Ach_%": "{:.2f}%",
            "Curr_Target": "{:,.2f}",
            "Curr_Actual": "{:,.2f}",
            "Curr_Ach_%": "{:.2f}%",
            "MoM_Diff": "{:+,.2f}",
            "MoM_Growth_%": "{:+.2f}%",
            "Ach_Diff_pp": "{:+.2f} pp",
        },
        na_rep="-",
    )
    existing = [c for c in diff_cols if c in df.columns]
    if existing:
        styled = styled.map(color_val, subset=existing)
    return styled


# -----------------------------
# Sidebar Upload & Mapping
# -----------------------------
uploaded = st.sidebar.file_uploader(
    "ফাইল আপলোড করুন (Excel / CSV / PDF)",
    type=["xlsx", "xls", "csv", "pdf"],
)

if not uploaded:
    st.info("শুরু করতে বাম পাশের মেনু থেকে একটি Excel, CSV অথবা PDF ফাইল আপলোড করুন।")
    st.stop()

df_raw = load_uploaded_file(uploaded)
if df_raw.empty:
    st.error("ফাইল থেকে কোনো ডেটা পার্স করা যায়নি।")
    st.stop()

st.subheader("১. Raw Data Preview (Unlocked View)")
st.dataframe(df_raw, use_container_width=True, height=240)

cols = list(df_raw.columns)
c1, c2, c3, c4, c5 = st.columns(5)
branch_col = c1.selectbox("Branch / Entity কলাম", ["(None)"] + cols, index=1 if len(cols) > 0 else 0)
month_col = c2.selectbox("Month / Period কলাম", cols, index=min(1, len(cols) - 1))
metric_col = c3.selectbox("Metric / KPI কলাম (ঐচ্ছিক)", ["(None)"] + cols)
target_col = c4.selectbox("Target কলাম", cols, index=min(2, len(cols) - 1))
actual_col = c5.selectbox("Actual / Achievement কলাম", cols, index=min(3, len(cols) - 1))

df = df_raw.copy()
df["_month_str"] = df[month_col].astype(str).str.strip()
df["_month_dt"] = pd.to_datetime(df["_month_str"], errors="coerce")
df["_target"] = clean_numeric_series(df[target_col])
df["_actual"] = clean_numeric_series(df[actual_col])
df["_branch"] = df[branch_col].astype(str).str.strip() if branch_col != "(None)" else "All"
df["_metric"] = df[metric_col].astype(str).str.strip() if metric_col != "(None)" else "Portfolio"

df = df.dropna(subset=["_target", "_actual"])
if df.empty:
    st.error("Target বা Actual কলামে বৈধ সংখ্যা পাওয়া যায়নি।")
    st.stop()

# Sort periods chronologically if parseable, else lexicographically
if df["_month_dt"].notna().sum() >= max(2, int(0.6 * len(df))):
    df["_period_key"] = df["_month_dt"].dt.to_period("M").astype(str)
else:
    df["_period_key"] = df["_month_str"]

# Safe normalization before sorting periods
df["_period_key"] = (
    df["_period_key"]
    .fillna("")
    .astype(str)
    .str.strip()
)
df = df[df["_period_key"] != ""]

# Chronological sort if dates parse cleanly, otherwise safe string sort
parsed_periods = pd.to_datetime(df["_period_key"], errors="coerce")
if parsed_periods.notna().all():
    periods = (
        pd.DataFrame({"key": df["_period_key"], "dt": parsed_periods})
        .drop_duplicates("key")
        .sort_values("dt")["key"]
        .tolist()
    )
else:
    periods = sorted(df["_period_key"].unique(), key=lambda x: str(x))

p1, p2 = st.columns(2)
prev_period = p1.selectbox("পূর্ববর্তী মাস (Previous Month)", periods, index=len(periods) - 2)
curr_period = p2.selectbox("বর্তমান মাস (Current Month)", periods, index=len(periods) - 1)

# -----------------------------
# 2. MoM Comparison & Achievement
# -----------------------------
st.subheader("২. পূর্ববর্তী মাস বনাম বর্তমান মাস (তুলনামূলক টেবিল)")

group_cols = ["_branch", "_metric"] if metric_col != "(None)" else ["_branch"]

prev_df = (
    df[df["_period_key"] == prev_period]
    .groupby(group_cols, as_index=False)[["_target", "_actual"]]
    .sum()
    .rename(columns={"_target": "Prev_Target", "_actual": "Prev_Actual"})
)
curr_df = (
    df[df["_period_key"] == curr_period]
    .groupby(group_cols, as_index=False)[["_target", "_actual"]]
    .sum()
    .rename(columns={"_target": "Curr_Target", "_actual": "Curr_Actual"})
)

comp = pd.merge(prev_df, curr_df, on=group_cols, how="outer").fillna(0)
comp["Prev_Ach_%"] = np.where(comp["Prev_Target"] > 0, (comp["Prev_Actual"] / comp["Prev_Target"]) * 100, np.nan)
comp["Curr_Ach_%"] = np.where(comp["Curr_Target"] > 0, (comp["Curr_Actual"] / comp["Curr_Target"]) * 100, np.nan)
comp["MoM_Diff"] = comp["Curr_Actual"] - comp["Prev_Actual"]
comp["MoM_Growth_%"] = np.where(
    comp["Prev_Actual"] != 0,
    ((comp["Curr_Actual"] - comp["Prev_Actual"]) / comp["Prev_Actual"].abs()) * 100,
    np.nan,
)
comp["Ach_Diff_pp"] = comp["Curr_Ach_%"] - comp["Prev_Ach_%"]

rename_map = {"_branch": "Branch", "_metric": "Metric"}
comp_view = comp.rename(columns=rename_map)

# KPI Summary
tot_prev_t = comp["Prev_Target"].sum()
tot_prev_a = comp["Prev_Actual"].sum()
tot_curr_t = comp["Curr_Target"].sum()
tot_curr_a = comp["Curr_Actual"].sum()
curr_ach = (tot_curr_a / tot_curr_t * 100) if tot_curr_t > 0 else 0.0
prev_ach = (tot_prev_a / tot_prev_t * 100) if tot_prev_t > 0 else 0.0

k1, k2, k3, k4 = st.columns(4)
k1.metric(f"{curr_period} Target", f"{tot_curr_t:,.2f}")
k2.metric(f"{curr_period} Actual", f"{tot_curr_a:,.2f}", f"{tot_curr_a - tot_prev_a:+,.2f} vs {prev_period}")
k3.metric(f"{curr_period} Achievement %", f"{curr_ach:.2f}%", f"{curr_ach - prev_ach:+.2f} pp")
k4.metric("Target Gap (Curr)", f"{tot_curr_a - tot_curr_t:+,.2f}")

st.dataframe(
    style_variance_table(comp_view, ["MoM_Diff", "MoM_Growth_%", "Ach_Diff_pp"]),
    use_container_width=True,
    height=340,
)

# -----------------------------
# 3. ML: Regression & Classification
# -----------------------------
st.subheader("৩. Scikit-learn / XGBoost — Target Attainment মডেল")

ml_df = df.copy()
ml_df["ach_ratio"] = np.where(ml_df["_target"] > 0, ml_df["_actual"] / ml_df["_target"], 0.0)
ml_df["target_met"] = (ml_df["ach_ratio"] >= 1.0).astype(int)

model_choice = st.selectbox(
    "অ্যালগরিদম নির্বাচন করুন",
    ["RandomForest (Sklearn)"] + (["XGBoost"] if HAS_XGB else []),
)

if len(ml_df) >= 12 and ml_df["target_met"].nunique() >= 2:
    cat_cols = ["_branch", "_metric", "_period_key"]
    num_cols = ["_target"]

    X = ml_df[cat_cols + num_cols]
    y_reg = ml_df["ach_ratio"]
    y_clf = ml_df["target_met"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )

    X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
        X, y_reg, y_clf, test_size=0.25, random_state=42
    )

    if model_choice == "XGBoost" and HAS_XGB:
        reg_estimator = XGBRegressor(n_estimators=120, max_depth=4, learning_rate=0.08, random_state=42)
        clf_estimator = XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.08, eval_metric="logloss", random_state=42)
    else:
        reg_estimator = RandomForestRegressor(n_estimators=150, random_state=42)
        clf_estimator = RandomForestClassifier(n_estimators=150, random_state=42)

    reg_pipe = Pipeline([("prep", preprocessor), ("model", reg_estimator)])
    clf_pipe = Pipeline([("prep", preprocessor), ("model", clf_estimator)])

    reg_pipe.fit(X_train, yr_train)
    clf_pipe.fit(X_train, yc_train)

    yr_pred = reg_pipe.predict(X_test)
    mae = mean_absolute_error(yr_test, yr_pred)
    r2 = r2_score(yr_test, yr_pred) if len(yr_test) > 1 else np.nan

    m1, m2 = st.columns(2)
    m1.metric("Regression MAE (Ach Ratio)", f"{mae:.3f}")
    m2.metric("Regression R²", f"{r2:.3f}" if pd.notna(r2) else "N/A")

    # Next-month / current-period risk & shortfall action plan
    curr_pred_df = comp.copy()
    curr_pred_df["_period_key"] = curr_period
    curr_pred_df["_target"] = curr_pred_df["Curr_Target"]
    curr_pred_df["Pred_Ach_Ratio"] = reg_pipe.predict(curr_pred_df[cat_cols + num_cols])
    curr_pred_df["Target_Met_Prob_%"] = clf_pipe.predict_proba(curr_pred_df[cat_cols + num_cols])[:, 1] * 100
    curr_pred_df["Required_Gap_To_100%"] = np.maximum(0.0, curr_pred_df["Curr_Target"] - curr_pred_df["Curr_Actual"])
    curr_pred_df["Action_Status"] = np.where(
        curr_pred_df["Target_Met_Prob_%"] >= 70,
        "On Track",
        np.where(curr_pred_df["Target_Met_Prob_%"] >= 40, "Watchlist", "High Risk - Push Needed"),
    )

    action_cols = ["_branch"] + (["_metric"] if metric_col != "(None)" else []) + [
        "Curr_Target",
        "Curr_Actual",
        "Required_Gap_To_100%",
        "Pred_Ach_Ratio",
        "Target_Met_Prob_%",
        "Action_Status",
    ]
    st.dataframe(
        curr_pred_df[action_cols].rename(columns={"_branch": "Branch", "_metric": "Metric"}),
        use_container_width=True,
    )
else:
    # Heuristic / Gap-based fallback when dataset is small
    st.info("ML ট্রেনিংয়ের জন্য পর্যাপ্ত বৈচিত্র্যময় সারি কম থাকায় Rule-based Target Gap Action Plan দেখানো হলো।")
    gap_df = comp.copy()
    gap_df["Shortfall_To_Target"] = np.maximum(0.0, gap_df["Curr_Target"] - gap_df["Curr_Actual"])
    gap_df["Daily_Run_Rate_Needed_30d"] = gap_df["Shortfall_To_Target"] / 30.0
    st.dataframe(gap_df, use_container_width=True)

# -----------------------------
# 4. Optional LLM Executive Summary
# -----------------------------
st.subheader("৪. LLM Executive Summary (ঐচ্ছিক)")
api_key = os.getenv("GEMINI_API_KEY", "")
if st.button("Gemini দিয়ে সামারি তৈরি করুন"):
    if not HAS_GENAI or not api_key:
        st.warning("LLM সামারির জন্য `google-genai` ইনস্টল এবং `GEMINI_API_KEY` সেট থাকতে হবে।")
    else:
        client = genai.Client(api_key=api_key)
        summary_payload = comp_view.head(25).to_csv(index=False)
        prompt = (
            f"পূর্ববর্তী মাস ({prev_period}) বনাম বর্তমান মাস ({curr_period}) এর তুলনামূলক ডেটা নিচে দেওয়া হলো:\n"
            f"{summary_payload}\n"
            "বাংলায় সংক্ষিপ্ত ৩-৪টি পয়েন্টে অর্জনের হার, সবচেয়ে ভালো ও পিছিয়ে থাকা শাখা/মেট্রিক এবং পরবর্তী মাসের করণীয় লিখুন।"
        )
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        st.markdown(resp.text)

# -----------------------------
# 5. Export
# -----------------------------
out_buf = io.BytesIO()
with pd.ExcelWriter(out_buf, engine="openpyxl") as writer:
    comp_view.to_excel(writer, sheet_name="MoM_Comparison", index=False)
    df_raw.to_excel(writer, sheet_name="Raw_Data", index=False)

st.download_button(
    label="📥 তুলনামূলক রিপোর্ট (Excel) ডাউনলোড করুন",
    data=out_buf.getvalue(),
    file_name=f"mom_comparison_{prev_period}_to_{curr_period}.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
