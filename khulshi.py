import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Regional Data & Prediction Dashboard", layout="wide")
st.title("📊 রিজিওনাল ডেটা ও প্রিডিকশন ড্যাশবোর্ড")

BRANCH_COORDS = {
    "Bayazid Bostami": (22.3850, 91.8150),
    "Bandartilla": (22.2950, 91.7950),
    "Santir Hat": (22.4500, 91.8300),
    "Khuslhi Sadar ME": (22.3650, 91.8250),
    "Madarbari ME": (22.3330, 91.8290),
    "Chandgoan ME": (22.3750, 91.8550),
}

@st.cache_data
def load_regional_excel(file_or_path, sheet_name="Sheet1"):
    raw = pd.read_excel(file_or_path, sheet_name=sheet_name, header=None)

    # কোন সারিতে 'Branch Name' (বা 'Branch') আছে তা স্বয়ংক্রিয়ভাবে খুঁজে বের করা
    header_row_idx = None
    for idx in range(min(15, len(raw))):  # প্রথম ১৫ সারির মধ্যে খুঁজবে
        row_values = [str(v).strip().lower() for v in raw.iloc[idx].tolist()]
        if "branch name" in row_values or "branch" in row_values:
            header_row_idx = idx
            break

    # যদি না পাওয়া যায়, তবে এরর দেখিয়ে থামবে
    if header_row_idx is None:
        st.error(f"'{sheet_name}' শিটে 'Branch Name' হেডার পাওয়া যায়নি। প্রথম সারি: {raw.iloc[0].tolist()}")
        st.stop()

    # সঠিক হেডার ও ডেটা আলাদা করা
    headers = [str(h).strip() for h in raw.iloc[header_row_idx].tolist()]
    rows = []
    for r_idx in range(header_row_idx + 1, len(raw)):
        first_val = raw.iloc[r_idx, 0]
        if pd.isna(first_val) or str(first_val).strip() == "":
            continue
        # সাব-হেডার সারি (যেমন 'November 01-30') বাদ দেওয়ার জন্য চেক
        row_text = " ".join(str(v) for v in raw.iloc[r_idx].tolist() if pd.notna(v)).lower()
        if "november" in row_text and len(raw.iloc[r_idx].dropna()) <= 2:
            continue

        row = {}
        for c_idx, col in enumerate(headers):
            val = raw.iloc[r_idx, c_idx]
            if col.lower() in ["branch name", "branch"]:
                row["Branch Name"] = str(val).strip()
            else:
                row[col] = pd.to_numeric(val, errors="coerce")
        rows.append(row)

    df = pd.DataFrame(rows)

    # যদি 'Branch Name' না থাকে কিন্তু 'Branch' থাকে, তা রিনেম করা
    if "Branch Name" not in df.columns and "Branch" in df.columns:
        df = df.rename(columns={"Branch": "Branch Name"})

    # প্রয়োজনীয় কলাম না থাকলে 0 দিয়ে ডিফল্ট তৈরি
    for col in ["Member", "Savings", "Outstanding", "Borrower", "Over Due", "Total Due", "Due Net", "Due Collection", "OTR", "PAR"]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["lat"] = df["Branch Name"].map(lambda x: BRANCH_COORDS.get(x, (22.3569, 91.7832))[0])
    df["lon"] = df["Branch Name"].map(lambda x: BRANCH_COORDS.get(x, (22.3569, 91.7832))[1])
    df["Risk_Score"] = (df["PAR"] * 0.6 + (100.0 - df["OTR"]) * 0.4).round(2)
    df["Pred_Cons"] = (df["Due Net"] * (df["OTR"] / 100.0) * 0.90).round(0)
    df["Pred_Base"] = (df["Due Net"] * (df["OTR"] / 100.0)).round(0)
    df["Pred_Opt"]  = (df["Due Net"] * (df["OTR"] / 100.0) * 1.10).round(0)
    return df

st.sidebar.header("⚙️ কন্ট্রোল ও ফিল্টার")
uploaded = st.sidebar.file_uploader("Excel (.xlsx) বা CSV আপলোড করুন", type=["xlsx", "csv"])

if uploaded is not None:
    if uploaded.name.endswith(".csv"):
        df = pd.read_csv(uploaded)
        if "Risk_Score" not in df.columns and {"PAR", "OTR"}.issubset(df.columns):
            df["Risk_Score"] = (df["PAR"] * 0.6 + (100.0 - df["OTR"]) * 0.4).round(2)
    else:
        xls = pd.ExcelFile(uploaded)
        sheet = st.sidebar.selectbox("Sheet নির্বাচন করুন", xls.sheet_names)
        df = load_regional_excel(uploaded, sheet_name=sheet)
else:
    df = load_regional_excel("Regional Data.xlsx", sheet_name="Sheet1")
    st.sidebar.info("Regional Data.xlsx (Sheet1) লোড করা হয়েছে।")

branches = ["সব শাখা"] + sorted(df["Branch Name"].dropna().unique().tolist())
selected_branch = st.sidebar.selectbox("শাখা নির্বাচন করুন", branches)
scenario = st.sidebar.selectbox("প্রিডিকশন সিনারিও", ["Conservative (-10%)", "Base (OTR-based)", "Optimistic (+10%)"])

view_df = df if selected_branch == "সব শাখা" else df[df["Branch Name"] == selected_branch]

# KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Member", f"{view_df['Member'].sum():,.0f}")
k2.metric("Outstanding", f"{view_df['Outstanding'].sum():,.0f}")
k3.metric("Over Due", f"{view_df['Over Due'].sum():,.0f}")
k4.metric("Due Collection", f"{view_df['Due Collection'].sum():,.0f}")

tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 প্রিডিকশন (Scenario & Forecast)",
    "📊 শাখা তুলনা",
    "🗺️ ম্যাপ লোকেশন",
    "🌊 3D Sine Wave"
])

with tab1:
    pred_col = {
        "Conservative (-10%)": "Pred_Cons",
        "Base (OTR-based)": "Pred_Base",
        "Optimistic (+10%)": "Pred_Opt",
    }[scenario]

    st.subheader(f"পরবর্তী মাস প্রিডিকশন — {scenario}")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(view_df))
    w = 0.36
    ax.bar(x - w/2, view_df["Due Collection"], w, label="Actual Due Collection", color="#1f77b4")
    ax.bar(x + w/2, view_df[pred_col], w, label=f"Predicted ({scenario})", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(view_df["Branch Name"], rotation=20, ha="right")
    ax.set_ylabel("Amount")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

    cols_show = ["Branch Name", "OTR", "PAR", "Risk_Score", "Due Net", "Due Collection", "Pred_Cons", "Pred_Base", "Pred_Opt"]
    st.dataframe(view_df[[c for c in cols_show if c in view_df.columns]], use_container_width=True)

    # Multi-month history থাকলে LinearRegression সক্রিয় হবে
    if "Date" in df.columns and df["Date"].nunique() >= 2:
        months_ahead = st.slider("কত মাসের টাইম-সিরিজ প্রিডিকশন?", 1, 12, 6)
        ts = view_df.groupby("Date")["Due Collection"].sum().reset_index().sort_values("Date")
        ts["idx"] = np.arange(len(ts))
        model = LinearRegression().fit(ts[["idx"]], ts["Due Collection"])
        fut_idx = np.arange(len(ts), len(ts) + months_ahead).reshape(-1, 1)
        st.line_chart(pd.Series(model.predict(fut_idx), name="Forecast"))

with tab2:
    st.subheader("শাখাভিত্তিক ডেটা ও Risk Score")
    fig2, ax2 = plt.subplots(figsize=(9, 4))
    colors = ["#d62728" if r > 10 else "#2ca02c" for r in view_df["Risk_Score"]]
    ax2.barh(view_df["Branch Name"], view_df["Risk_Score"], color=colors)
    ax2.set_xlabel("Risk Score (0.6*PAR + 0.4*(100-OTR))")
    ax2.invert_yaxis()
    st.pyplot(fig2)
    st.dataframe(view_df, use_container_width=True)

with tab3:
    st.subheader("শাখাসমূহের ম্যাপ লোকেশন")
    st.map(view_df[["lat", "lon"]].drop_duplicates())

with tab4:
    st.subheader("Matplotlib 3D Sine Wave")
    freq = st.slider("Frequency", 0.5, 3.0, 1.0, 0.1)
    xg, yg = np.meshgrid(np.linspace(-5, 5, 50), np.linspace(-5, 5, 50))
    zg = np.sin(freq * np.sqrt(xg**2 + yg**2))
    fig3 = plt.figure(figsize=(8, 4.8))
    ax3 = fig3.add_subplot(111, projection="3d")
    surf = ax3.plot_surface(xg, yg, zg, cmap="viridis", edgecolor="none")
    fig3.colorbar(surf, shrink=0.55)
    st.pyplot(fig3)
