import os
import json
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

import openpyxl
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="খুলশী রিজিওন | ১২ মাসের ড্যাশবোর্ড",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: #ffffff;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.18);
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        color: #ffffff;
    }
    .main-header p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #cbd5e1;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #1e3a8a;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.6rem;
    }
    .kpi-title {
        font-size: 0.8rem;
        color: #64748b;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.25rem;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.15rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 10px 18px;
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------
# Persistent Storage Setup
# ---------------------------------------------------------
STORAGE_DIR = "saved_data"
SAVED_FILE = os.path.join(STORAGE_DIR, "uploaded_report.xlsx")
META_FILE = os.path.join(STORAGE_DIR, "meta.json")
os.makedirs(STORAGE_DIR, exist_ok=True)


def save_uploaded_file(uploaded_file):
    with open(SAVED_FILE, "wb") as f:
        f.write(uploaded_file.getbuffer())
    meta = {
        "filename": uploaded_file.name,
        "uploaded_at": datetime.now().strftime("%Y-%m-%d %I:%M:%S %p"),
        "size_kb": round(len(uploaded_file.getbuffer()) / 1024, 1),
    }
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def delete_saved_file():
    if os.path.exists(SAVED_FILE):
        os.remove(SAVED_FILE)
    if os.path.exists(META_FILE):
        os.remove(META_FILE)


def get_saved_meta():
    if os.path.exists(SAVED_FILE) and os.path.exists(META_FILE):
        try:
            with open(META_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {"filename": "uploaded_report.xlsx", "uploaded_at": "Unknown", "size_kb": 0}
    return None


# ---------------------------------------------------------
# Constants & Metric Metadata
# ---------------------------------------------------------
PERCENT_METRICS = {"OTR", "PAR"}
LOWER_IS_BETTER = {"Due", "Total Due", "PAR", "Savings Refund", "Total Expense"}

METRIC_ORDER = [
    "Samity", "Member", "Borrower", "Disbursment", "Loan Collection",
    "Outstanding", "Savings Collection", "Savings Refund", "Savings Balance",
    "Due", "Total Due", "OTR", "PAR", "FDR",
    "Total Income", "Total Expense", "Profit"
]


def to_float(val):
    if val is None or (isinstance(val, str) and val.strip() in ("", "#DIV/0!", "-", "#VALUE!")):
        return np.nan
    try:
        return float(val)
    except (ValueError, TypeError):
        return np.nan


def parse_excel_data(filepath):
    wb = openpyxl.load_workbook(filepath, data_only=True)
    if "ডাটা ইনপুট" not in wb.sheetnames:
        raise ValueError("ফাইলে 'ডাটা ইনপুট' শিটটি পাওয়া যায়নি!")

    ws = wb["ডাটা ইনপুট"]
    records = []
    months_seen = []

    r = 1
    max_r = ws.max_row
    while r <= max_r:
        cell_a = ws.cell(r, 1).value
        cell_b = ws.cell(r, 2).value
        if isinstance(cell_a, datetime) or (isinstance(cell_b, str) and cell_b.strip().lower() == "branch name"):
            if isinstance(cell_a, datetime):
                month_label = cell_a.strftime("%b-%y")
                month_sort = cell_a
            else:
                month_label = str(cell_a).strip() if cell_a else f"Month_{len(months_seen)+1}"
                month_sort = datetime(2026, 7, 1)

            if month_label not in months_seen:
                months_seen.append(month_label)

            headers = {}
            for c in range(3, ws.max_column + 1):
                h = ws.cell(r, c).value
                if h is not None and str(h).strip() != "":
                    headers[c] = str(h).strip()

            br_r = r + 1
            while br_r <= max_r:
                b_name = ws.cell(br_r, 2).value
                if b_name is None:
                    break
                b_str = str(b_name).strip()
                if b_str == "" or b_str.lower() in ("branch name", "total"):
                    break

                row_dict = {
                    "Month": month_label,
                    "MonthDate": month_sort,
                    "Branch": b_str,
                }
                for c, h_name in headers.items():
                    row_dict[h_name] = to_float(ws.cell(br_r, c).value)
                records.append(row_dict)
                br_r += 1
            r = br_r + 1
        else:
            r += 1

    df_branch = pd.DataFrame(records)
    if df_branch.empty:
        raise ValueError("'ডাটা ইনপুট' শিট থেকে কোনো ব্রাঞ্চ ডাটা পাওয়া যায়নি।")

    metrics = [m for m in METRIC_ORDER if m in df_branch.columns]
    for c in df_branch.columns:
        if c not in ("Month", "MonthDate", "Branch") and c not in metrics:
            metrics.append(c)

    agg_dict = {m: ("mean" if m in PERCENT_METRICS else "sum") for m in metrics}
    df_monthly = (
        df_branch.groupby(["Month", "MonthDate"], sort=False, as_index=False)
        .agg(agg_dict)
        .sort_values("MonthDate")
        .reset_index(drop=True)
    )
    ordered_months = df_monthly["Month"].tolist()

    targets = {}
    if "মাসিক সারসংক্ষেপ" in wb.sheetnames:
        ws_sum = wb["মাসিক সারসংক্ষেপ"]
        for rr in range(3, ws_sum.max_row + 1):
            comp = ws_sum.cell(rr, 1).value
            tgt = ws_sum.cell(rr, 15).value
            if comp is not None and isinstance(comp, str):
                t_val = to_float(tgt)
                if not np.isnan(t_val):
                    targets[comp.strip()] = t_val

    return df_branch, df_monthly, ordered_months, metrics, targets


def fmt_num(val, metric_name=""):
    if pd.isna(val):
        return "—"
    if metric_name in PERCENT_METRICS:
        return f"{val:.2f}%"
    return f"{val:,.0f}"


def style_comparison_df(df):
    def color_diff(val, row_metric):
        if pd.isna(val) or val == 0:
            return "color: #475569;"
        is_good = (val < 0) if row_metric in LOWER_IS_BETTER else (val > 0)
        if is_good:
            return "background-color: #dcfce7; color: #166534; font-weight: 600;"
        return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"

    def apply_row_style(row):
        styles = [""] * len(row)
        metric = row["কম্পোনেন্ট (Metric)"]
        for i, col in enumerate(row.index):
            if col in ("পার্থক্য (Diff)", "পরিবর্তন (%)"):
                styles[i] = color_diff(row["_raw_diff"], metric)
        return styles

    return (
        df.style
        .apply(apply_row_style, axis=1)
        .hide(axis="columns", subset=["_raw_diff"])
    )


# ---------------------------------------------------------
# Sidebar: Persistent Upload & Controls
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 📂 ফাইল ম্যানেজমেন্ট")
    meta = get_saved_meta()

    if meta:
        st.success(f"**সেভ করা ফাইল:** {meta['filename']}")
        st.caption(f"আপলোডের সময়: {meta['uploaded_at']} ({meta['size_kb']} KB)")
        st.info("এই ফাইলটি স্থায়ীভাবে সেভ করা আছে। আপনি ওয়েবসাইট থেকে বের হয়ে আবার ঢুকলেও ডাটা থাকবে।")

        if st.button("🗑️ সেভ করা ফাইল ডিলিট করুন", type="secondary", use_container_width=True):
            delete_saved_file()
            st.rerun()
        st.markdown("---")
        uploaded_new = st.file_uploader("নতুন Excel ফাইল দিয়ে আপডেট করুন", type=["xlsx", "xls"])
        if uploaded_new is not None:
            save_uploaded_file(uploaded_new)
            st.success("নতুন ফাইল সফলভাবে সেভ হয়েছে!")
            st.rerun()
    else:
        st.warning("এখনো কোনো Excel ফাইল আপলোড করা হয়নি।")
        uploaded = st.file_uploader("Excel ফাইল আপলোড করুন (.xlsx)", type=["xlsx", "xls"])
        if uploaded is not None:
            save_uploaded_file(uploaded)
            st.success("ফাইল সফলভাবে সেভ হয়েছে!")
            st.rerun()

# ---------------------------------------------------------
# Main Header
# ---------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>📊 খুলশী রিজিওন | ১২ মাসের পারফরম্যান্স ড্যাশবোর্ড</h1>
        <p>মাসিক ও ব্রাঞ্চ-ভিত্তিক বিশ্লেষণ এবং যেকোনো ২টি মাসের তুলনামূলক পার্থক্য (FY 2026–27)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not os.path.exists(SAVED_FILE):
    st.markdown(
        """
        ### শুরু করার নিয়ম:
        1. বাম পাশের সাইডবার থেকে আপনার **`00 Khulshi Region July26-June27_Report_Dashboard.xlsx`** ফাইলটি আপলোড করুন।
        2. একবার আপলোড করলে ফাইলটি স্থায়ীভাবে সেভ হয়ে থাকবে।
        3. ডাটা মুছে ফেলতে চাইলে **"🗑️ সেভ করা ফাইল ডিলিট করুন"** বাটনে ক্লিক করুন।
        """
    )
    st.stop()

try:
    df_branch, df_monthly, ordered_months, metrics, targets = parse_excel_data(SAVED_FILE)
except Exception as e:
    st.error(f"ফাইল পড়তে সমস্যা হয়েছে: {e}")
    st.stop()

active_months = df_monthly.loc[df_monthly["Outstanding"].fillna(0) > 0, "Month"].tolist() or ordered_months
default_latest = active_months[-1]
default_prev = active_months[-2] if len(active_months) >= 2 else active_months[0]

with st.sidebar:
    st.markdown("### 🎛️ ড্যাশবোর্ড ফিল্টার")
    selected_month_kpi = st.selectbox(
        "সারাংশ ও KPI এর জন্য মাস",
        options=ordered_months,
        index=ordered_months.index(default_latest),
    )
    all_branches = sorted(df_branch["Branch"].unique().tolist())

tab_overview, tab_compare, tab_trends, tab_branch, tab_raw = st.tabs([
    "📌 একনজরে (Overview)",
    "⚖️ ২টি মাসের তুলনা",
    "📈 ১২ মাসের ট্রেন্ড",
    "🏢 ব্রাঞ্চ বিশ্লেষণ",
    "📋 ডাটা টেবিল",
])

with tab_overview:
    row_sel = df_monthly[df_monthly["Month"] == selected_month_kpi].iloc[0]
    st.subheader(f"{selected_month_kpi} মাসের মূল সূচকসমূহ (Region Total / Average)")

    kpi_cols = st.columns(4)
    kpis = [
        ("মোট সদস্য (Member)", row_sel.get("Member", np.nan), "Member", "#1e3a8a"),
        ("মোট ঋণী (Borrower)", row_sel.get("Borrower", np.nan), "Borrower", "#0284c7"),
        ("মোট ঋণ স্থিতি (Outstanding)", row_sel.get("Outstanding", np.nan), "Outstanding", "#0f766e"),
        ("মোট সঞ্চয় স্থিতি (Savings)", row_sel.get("Savings Balance", np.nan), "Savings Balance", "#047857"),
        ("মোট বকেয়া (Total Due)", row_sel.get("Total Due", np.nan), "Total Due", "#b91c1c"),
        ("গড় OTR", row_sel.get("OTR", np.nan), "OTR", "#15803d"),
        ("গড় PAR", row_sel.get("PAR", np.nan), "PAR", "#c2410c"),
        ("মোট বিতরণ (Disbursment)", row_sel.get("Disbursment", np.nan), "Disbursment", "#4338ca"),
    ]

    for idx, (label, val, m_key, color) in enumerate(kpis):
        with kpi_cols[idx % 4]:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-left-color: {color};">
                    <div class="kpi-title">{label}</div>
                    <div class="kpi-value">{fmt_num(val, m_key)}</div>
                    <div class="kpi-sub">মাস: {selected_month_kpi}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.subheader("১২ মাসের সারসংক্ষেপ (Monthly Summary Table)")
    disp_cols = ["Month"] + [m for m in ["Member", "Borrower", "Disbursment", "Outstanding", "Savings Balance", "Due", "Total Due", "OTR", "PAR", "Profit"] if m in metrics]
    df_sum_disp = df_monthly[disp_cols].copy()
    for m in disp_cols[1:]:
        df_sum_disp[m] = df_sum_disp[m].apply(lambda x, mk=m: fmt_num(x, mk))
    st.dataframe(df_sum_disp, use_container_width=True, hide_index=True)

with tab_compare:
    st.subheader("যেকোনো ২টি মাসের তুলনামূলক বিশ্লেষণ")
    c1, c2, c3 = st.columns([1.2, 1.2, 1.4])
    with c1:
        month_1 = st.selectbox("১ম মাস নির্বাচন করুন (Base Month)", options=ordered_months, index=ordered_months.index(default_prev), key="comp_m1")
    with c2:
        month_2 = st.selectbox("২য় মাস নির্বাচন করুন (Compare Month)", options=ordered_months, index=ordered_months.index(default_latest), key="comp_m2")
    with c3:
        branch_filter = st.selectbox("ব্রাঞ্চ নির্বাচন করুন", options=["সকল ব্রাঞ্চ (Region Total)"] + all_branches, index=0, key="comp_branch")

    if branch_filter == "সকল ব্রাঞ্চ (Region Total)":
        data_m1 = df_monthly[df_monthly["Month"] == month_1].iloc[0]
        data_m2 = df_monthly[df_monthly["Month"] == month_2].iloc[0]
    else:
        b_m1 = df_branch[(df_branch["Month"] == month_1) & (df_branch["Branch"] == branch_filter)]
        b_m2 = df_branch[(df_branch["Month"] == month_2) & (df_branch["Branch"] == branch_filter)]
        data_m1 = b_m1.iloc[0] if not b_m1.empty else pd.Series(dtype=float)
        data_m2 = b_m2.iloc[0] if not b_m2.empty else pd.Series(dtype=float)

    comp_rows = []
    for m in metrics:
        v1 = to_float(data_m1.get(m, np.nan))
        v2 = to_float(data_m2.get(m, np.nan))
        diff = (v2 - v1) if (not np.isnan(v1) and not np.isnan(v2)) else np.nan
        if not np.isnan(diff) and not np.isnan(v1) and v1 != 0:
            pct_str = f"{(diff / abs(v1)) * 100:+.2f}%"
        elif m in PERCENT_METRICS and not np.isnan(diff):
            pct_str = f"{diff:+.2f} pp"
        else:
            pct_str = "—"

        diff_str = (
            f"{diff:+.2f}%" if (m in PERCENT_METRICS and not np.isnan(diff))
            else (f"{diff:+,.0f}" if not np.isnan(diff) else "—")
        )

        comp_rows.append({
            "কম্পোনেন্ট (Metric)": m,
            f"{month_1}": fmt_num(v1, m),
            f"{month_2}": fmt_num(v2, m),
            "পার্থক্য (Diff)": diff_str,
            "পরিবর্তন (%)": pct_str,
            "_raw_diff": diff,
        })

    df_comp = pd.DataFrame(comp_rows)
    st.caption("সবুজ রঙ = ইতিবাচক পরিবর্তন (উন্নতি) | লাল রঙ = নেতিবাচক পরিবর্তন (সতর্কতা)।")
    st.dataframe(style_comparison_df(df_comp), use_container_width=True, hide_index=True, height=580)

    csv_export = df_comp.drop(columns=["_raw_diff"]).to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="📥 তুলনামূলক টেবিল CSV হিসেবে ডাউনলোড করুন",
        data=csv_export,
        file_name=f"comparison_{month_1}_vs_{month_2}.csv",
        mime="text/csv",
    )

with tab_trends:
    st.subheader("১২ মাসের ট্রেন্ড চার্ট (Interactive Visualization)")
    trend_metric = st.selectbox("যে সূচকের ট্রেন্ড দেখতে চান:", options=metrics, index=metrics.index("Outstanding") if "Outstanding" in metrics else 0)
    fig = px.line(
        df_monthly,
        x="Month",
        y=trend_metric,
        markers=True,
        title=f"{trend_metric} — ১২ মাসের গতিপ্রকৃতি (Jul-26 থেকে Jun-27)",
        template="plotly_white",
    )
    fig.update_traces(line=dict(width=3, color="#1e3a8a"), marker=dict(size=8, color="#0ea5e9"))
    fig.update_layout(height=430, xaxis_title="মাস", yaxis_title=trend_metric)
    st.plotly_chart(fig, use_container_width=True)
    if trend_metric in targets:
        st.info(f"**বার্ষিক লক্ষ্যমাত্রা (Annual Target):** {fmt_num(targets[trend_metric], trend_metric)}")

with tab_branch:
    st.subheader(f"ব্রাঞ্চ-ভিত্তিক তুলনা ({selected_month_kpi})")
    br_metric = st.selectbox("ব্রাঞ্চ তুলনার সূচক:", options=metrics, index=metrics.index("Outstanding") if "Outstanding" in metrics else 0, key="br_metric_sel")
    df_b_sel = df_branch[df_branch["Month"] == selected_month_kpi].copy().sort_values(br_metric, ascending=False)
    fig_br = px.bar(
        df_b_sel,
        x="Branch",
        y=br_metric,
        text_auto=".2s" if br_metric not in PERCENT_METRICS else ".2f",
        color="Branch",
        title=f"{selected_month_kpi} মাসে ব্রাঞ্চ অনুযায়ী {br_metric}",
        template="plotly_white",
    )
    fig_br.update_layout(showlegend=False, height=400, xaxis_title="ব্রাঞ্চ", yaxis_title=br_metric)
    st.plotly_chart(fig_br, use_container_width=True)
    st.dataframe(df_b_sel[["Branch"] + metrics], use_container_width=True, hide_index=True)

with tab_raw:
    st.subheader("সম্পূর্ণ ডাটা টেবিল (ডাটা ইনপুট)")
    filter_br_raw = st.multiselect("ব্রাঞ্চ ফিল্টার", options=all_branches, default=all_branches)
    df_raw_view = df_branch[df_branch["Branch"].isin(filter_br_raw)].drop(columns=["MonthDate"])
    st.dataframe(df_raw_view, use_container_width=True, hide_index=True)
