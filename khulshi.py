import streamlit as st
import pandas as pd
import numpy as np
#import matplotlib.pyplot as plt
#import matplotlib.ticker as mticker

# ---------------------------------------------------
# পেজ কনফিগারেশন ও কাস্টম CSS
# ---------------------------------------------------
st.set_page_config(
    page_title="Regional Branch Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Matplotlib গ্লোবাল স্টাইল সেটআপ
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#f8fafc"
plt.rcParams["axes.edgecolor"] = "#cbd5e1"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.color"] = "#e2e8f0"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.linewidth"] = 0.7

st.markdown("""
    <style>
    .main {
        background-color: #f4f6f9;
    }
    .kpi-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
        padding: 20px;
        border-radius: 14px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06);
        border-left: 5px solid #2563eb;
        margin-bottom: 12px;
    }
    .kpi-card-green { border-left-color: #10b981; }
    .kpi-card-orange { border-left-color: #f59e0b; }
    .kpi-card-red { border-left-color: #ef4444; }
    .kpi-card-purple { border-left-color: #8b5cf6; }
    .kpi-title {
        font-size: 13px;
        color: #64748b;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 24px;
        color: #0f172a;
        font-weight: 700;
        margin: 0;
    }
    .kpi-sub {
        font-size: 12px;
        color: #64748b;
        margin-top: 4px;
    }
    .header-box {
        background: linear-gradient(90deg, #1e3a8a 0%, #2563eb 100%);
        padding: 24px 30px;
        border-radius: 16px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 6px 18px rgba(37, 99, 235, 0.25);
    }
    .header-box h1 {
        margin: 0;
        font-size: 28px;
        font-weight: 700;
    }
    .header-box p {
        margin: 6px 0 0 0;
        font-size: 15px;
        opacity: 0.9;
    }
    </style>
""", unsafe_allow_html=True)


# ---------------------------------------------------
# ডেটা লোড ও ক্লিনিং ফাংশন
# ---------------------------------------------------
@st.cache_data
def load_data(file_source):
    raw_df = pd.read_excel(file_source, sheet_name="Sheet1", header=None)

    headers = raw_df.iloc[1].tolist()
    df = raw_df.iloc[3:].copy()
    df.columns = headers

    df = df[df["Branch Name"].notna()].copy()
    df["Branch Name"] = df["Branch Name"].astype(str).str.strip()

    numeric_cols = [col for col in df.columns if col != "Branch Name"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["Total Cash"] = df["Cash at Hand"] + df["Cash at Bank"]
    df["Branch Type"] = df["Branch Name"].apply(lambda x: "ME Branch" if "ME" in x else "General Branch")
    return df


# ---------------------------------------------------
# হেল্পার ফাংশন (চার্টের ফরম্যাটিং)
# ---------------------------------------------------
def format_bdt_axis(ax, axis="y"):
    formatter = mticker.FuncFormatter(lambda x, pos: f"{x/1e6:.1f}M" if x >= 1e6 else (f"{x/1e3:.0f}K" if x >= 1e3 else f"{x:.0f}"))
    if axis == "y":
        ax.yaxis.set_major_formatter(formatter)
    else:
        ax.xaxis.set_major_formatter(formatter)


def style_ax(ax, title, ylabel="", xlabel=""):
    ax.set_title(title, fontsize=12, fontweight="bold", color="#0f172a", pad=12)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color="#475569")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, color="#475569")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------
# সাইডবার ফিল্টার ও ফাইল আপলোড
# ---------------------------------------------------
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2329/2329087.png", width=65)
st.sidebar.title("ড্যাশবোর্ড কন্ট্রোল")

uploaded_file = st.sidebar.file_uploader("নতুন Excel ফাইল আপলোড করুন (ঐচ্ছিক)", type=["xlsx"])
file_path = uploaded_file if uploaded_file is not None else "Regional Data.xlsx"

try:
    df = load_data(file_path)
except Exception as e:
    st.error(f"ফাইল লোড করতে সমস্যা হয়েছে: {e}")
    st.stop()

branch_type_filter = st.sidebar.radio(
    "ব্রাঞ্চের ধরন নির্বাচন করুন",
    options=["সকল ব্রাঞ্চ", "General Branch", "ME Branch"]
)

if branch_type_filter != "সকল ব্রাঞ্চ":
    filtered_df = df[df["Branch Type"] == branch_type_filter]
else:
    filtered_df = df.copy()

selected_branches = st.sidebar.multiselect(
    "নির্দিষ্ট ব্রাঞ্চ বাছাই করুন",
    options=filtered_df["Branch Name"].tolist(),
    default=filtered_df["Branch Name"].tolist()
)

filtered_df = filtered_df[filtered_df["Branch Name"].isin(selected_branches)]

if filtered_df.empty:
    st.warning("অনুগ্রহ করে সাইডবার থেকে অন্তত একটি ব্রাঞ্চ নির্বাচন করুন।")
    st.stop()


# ---------------------------------------------------
# হেডার ব্যানার
# ---------------------------------------------------
st.markdown("""
    <div class="header-box">
        <h1>📊 Regional Branch Performance Dashboard</h1>
        <p>প্রতিবেদনের সময়কাল: নভেম্বর ০১–৩০ &nbsp;|&nbsp; উৎস: Regional Data.xlsx (Matplotlib Edition)</p>
    </div>
""", unsafe_allow_html=True)


# ---------------------------------------------------
# KPI কার্ডসমূহ
# ---------------------------------------------------
total_members = int(filtered_df["Member"].sum())
total_borrowers = int(filtered_df["Borrower"].sum())
total_savings = filtered_df["Savings"].sum()
total_outstanding = filtered_df["Outstanding"].sum()
total_due = filtered_df["Total Due"].sum()
avg_otr = filtered_df["OTR"].mean()
avg_par = filtered_df["PAR"].mean()
total_cash = filtered_df["Total Cash"].sum()

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">মোট সদস্য (Members)</div>
            <div class="kpi-value">{total_members:,}</div>
            <div class="kpi-sub">ঋণগ্রহীতা: {total_borrowers:,} জন</div>
        </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
        <div class="kpi-card kpi-card-green">
            <div class="kpi-title">মোট সঞ্চয় (Savings)</div>
            <div class="kpi-value">৳ {total_savings:,.0f}</div>
            <div class="kpi-sub">{len(filtered_df)}টি ব্রাঞ্চের সমন্বিত</div>
        </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
        <div class="kpi-card kpi-card-purple">
            <div class="kpi-title">মোট ঋণ স্থিতি (Outstanding)</div>
            <div class="kpi-value">৳ {total_outstanding:,.0f}</div>
            <div class="kpi-sub">মোট ক্যাশ (হাতে+ব্যাংকে): ৳ {total_cash:,.0f}</div>
        </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown(f"""
        <div class="kpi-card kpi-card-red">
            <div class="kpi-title">মোট বকেয়া (Total Due)</div>
            <div class="kpi-value">৳ {total_due:,.0f}</div>
            <div class="kpi-sub">গড় OTR: {avg_otr:.2f}% | গড় PAR: {avg_par:.2f}%</div>
        </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------
# ট্যাব ভিত্তিক ভিজ্যুয়ালাইজেশন (Matplotlib)
# ---------------------------------------------------
branches = filtered_df["Branch Name"].tolist()
x = np.arange(len(branches))
width = 0.36

tab1, tab2, tab3, tab4 = st.tabs([
    "💰 সঞ্চয় ও ঋণ বিশ্লেষণ",
    "⚠️ বকেয়া ও ঝুঁকি (Due & Risk)",
    "🏦 ক্যাশ ও আদায় (Cash & Collection)",
    "📋 ডেটা টেবিল ও ডাউনলোড"
])

# --- TAB 1: সঞ্চয় ও ঋণ বিশ্লেষণ ---
with tab1:
    col1, col2 = st.columns([3, 2])

    with col1:
        fig1, ax1 = plt.subplots(figsize=(8, 4.5))
        ax1.bar(x - width/2, filtered_df["Savings"], width, label="Savings", color="#10b981", zorder=3)
        ax1.bar(x + width/2, filtered_df["Outstanding"], width, label="Outstanding", color="#2563eb", zorder=3)
        ax1.set_xticks(x)
        ax1.set_xticklabels(branches, rotation=20, ha="right", fontsize=9)
        format_bdt_axis(ax1, "y")
        style_ax(ax1, "Savings vs Outstanding by Branch", ylabel="Amount (BDT)")
        ax1.legend(frameon=False)
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(6, 4.5))
        colors = plt.cm.Set2(np.linspace(0, 1, len(branches)))
        wedges, texts, autotexts = ax2.pie(
            filtered_df["Outstanding"],
            labels=branches,
            autopct="%1.1f%%",
            startangle=140,
            colors=colors,
            pctdistance=0.78,
            wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 1.5}
        )
        for text in texts:
            text.set_fontsize(8.5)
        for autotext in autotexts:
            autotext.set_fontsize(8)
            autotext.set_fontweight("bold")
        ax2.set_title("Share of Total Outstanding", fontsize=12, fontweight="bold", color="#0f172a", pad=12)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    # সদস্য ও ঋণগ্রহীতা
    fig3, ax3 = plt.subplots(figsize=(11, 3.8))
    b1 = ax3.bar(x - width/2, filtered_df["Member"], width, label="Member", color="#6366f1", zorder=3)
    b2 = ax3.bar(x + width/2, filtered_df["Borrower"], width, label="Borrower", color="#f59e0b", zorder=3)
    ax3.bar_label(b1, padding=3, fontsize=8, fmt="%d")
    ax3.bar_label(b2, padding=3, fontsize=8, fmt="%d")
    ax3.set_xticks(x)
    ax3.set_xticklabels(branches, rotation=15, ha="right", fontsize=9)
    style_ax(ax3, "Members vs Borrowers by Branch", ylabel="Count")
    ax3.legend(frameon=False)
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)


# --- TAB 2: বকেয়া ও ঝুঁকি (Due & Risk) ---
with tab2:
    col1, col2 = st.columns(2)

    with col1:
        fig4, ax4 = plt.subplots(figsize=(7, 4.5))
        new_due = filtered_df["New Due"].values
        curr_due = filtered_df["Current Due"].values
        over_due = filtered_df["Over Due"].values

        ax4.bar(x, new_due, width=0.5, label="New Due", color="#fbbf24", zorder=3)
        ax4.bar(x, curr_due, width=0.5, bottom=new_due, label="Current Due", color="#f97316", zorder=3)
        ax4.bar(x, over_due, width=0.5, bottom=new_due + curr_due, label="Over Due", color="#dc2626", zorder=3)

        ax4.set_xticks(x)
        ax4.set_xticklabels(branches, rotation=20, ha="right", fontsize=9)
        format_bdt_axis(ax4, "y")
        style_ax(ax4, "Due Breakdown by Branch", ylabel="Amount (BDT)")
        ax4.legend(frameon=False)
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close(fig4)

    with col2:
        fig5, ax5 = plt.subplots(figsize=(7, 4.5))
        r1 = ax5.bar(x - width/2, filtered_df["OTR"], width, label="OTR (%)", color="#10b981", zorder=3)
        r2 = ax5.bar(x + width/2, filtered_df["PAR"], width, label="PAR (%)", color="#ef4444", zorder=3)
        ax5.bar_label(r1, padding=3, fontsize=7.5, fmt="%.1f%%")
        ax5.bar_label(r2, padding=3, fontsize=7.5, fmt="%.1f%%")
        ax5.set_xticks(x)
        ax5.set_xticklabels(branches, rotation=20, ha="right", fontsize=9)
        ax5.set_ylim(0, max(filtered_df["OTR"].max(), filtered_df["PAR"].max()) * 1.18)
        style_ax(ax5, "OTR (%) vs PAR (%) by Branch", ylabel="Percentage (%)")
        ax5.legend(frameon=False)
        plt.tight_layout()
        st.pyplot(fig5)
        plt.close(fig5)


# --- TAB 3: ক্যাশ ও আদায় ---
with tab3:
    col1, col2 = st.columns(2)

    with col1:
        fig6, ax6 = plt.subplots(figsize=(7, 4.5))
        ax6.bar(x - width/2, filtered_df["Cash at Hand"], width, label="Cash at Hand", color="#f59e0b", zorder=3)
        ax6.bar(x + width/2, filtered_df["Cash at Bank"], width, label="Cash at Bank", color="#0ea5e9", zorder=3)
        ax6.set_xticks(x)
        ax6.set_xticklabels(branches, rotation=20, ha="right", fontsize=9)
        format_bdt_axis(ax6, "y")
        style_ax(ax6, "Cash at Hand vs Cash at Bank", ylabel="Amount (BDT)")
        ax6.legend(frameon=False)
        plt.tight_layout()
        st.pyplot(fig6)
        plt.close(fig6)

    with col2:
        sorted_df = filtered_df.sort_values("Due Collection", ascending=True)
        fig7, ax7 = plt.subplots(figsize=(7, 4.5))
        bars = ax7.barh(sorted_df["Branch Name"], sorted_df["Due Collection"], color="#0d9488", zorder=3)
        ax7.bar_label(bars, padding=4, fontsize=8.5, fmt="%.0f")
        format_bdt_axis(ax7, "x")
        ax7.set_title("Due Collection by Branch", fontsize=12, fontweight="bold", color="#0f172a", pad=12)
        ax7.set_xlabel("Amount (BDT)", fontsize=10, color="#475569")
        ax7.spines["top"].set_visible(False)
        ax7.spines["right"].set_visible(False)
        ax7.grid(axis="x", zorder=0)
        ax7.set_axisbelow(True)
        plt.tight_layout()
        st.pyplot(fig7)
        plt.close(fig7)


# --- TAB 4: ডেটা টেবিল ও ডাউনলোড ---
with tab4:
    st.subheader("বিস্তারিত ব্রাঞ্চ ডেটা")
    display_cols = [c for c in filtered_df.columns if c not in ["Branch Type"]]
    st.dataframe(
        filtered_df[display_cols].style.format({
            "Member": "{:,.0f}",
            "Borrower": "{:,.0f}",
            "Savings": "৳ {:,.0f}",
            "Outstanding": "৳ {:,.0f}",
            "New Due": "৳ {:,.0f}",
            "Current Due": "৳ {:,.0f}",
            "Over Due": "৳ {:,.0f}",
            "Total Due": "৳ {:,.0f}",
            "Due Net": "৳ {:,.0f}",
            "OTR": "{:.2f}%",
            "PAR": "{:.2f}%",
            "Cash at Hand": "৳ {:,.0f}",
            "Cash at Bank": "৳ {:,.0f}",
            "Due Collection": "৳ {:,.0f}",
            "Total Cash": "৳ {:,.0f}",
        }),
        use_container_width=True,
        hide_index=True
    )

    csv_data = filtered_df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 CSV হিসেবে ডাউনলোড করুন",
        data=csv_data,
        file_name="regional_branch_summary.csv",
        mime="text/csv"
    )