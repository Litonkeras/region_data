import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------
# পেজ কনফিগারেশন ও কাস্টম CSS
# ---------------------------------------------------
st.set_page_config(
    page_title="Regional Branch Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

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

    # কলাম হেডার (Row 1) এবং ব্রাঞ্চের নামসহ ডেটা (Rows 3 থেকে) আলাদা করা
    headers = raw_df.iloc[1].tolist()
    df = raw_df.iloc[3:].copy()
    df.columns = headers

    # নিচের Total সারি বাদ দেওয়া (যেখানে Branch Name খালি)
    df = df[df["Branch Name"].notna()].copy()
    df["Branch Name"] = df["Branch Name"].astype(str).str.strip()

    # সংখ্যাগত কলামগুলো numeric-এ রূপান্তর
    numeric_cols = [col for col in df.columns if col != "Branch Name"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # অতিরিক্ত হেল্পার কলাম
    df["Total Cash"] = df["Cash at Hand"] + df["Cash at Bank"]
    df["Branch Type"] = df["Branch Name"].apply(lambda x: "ME Branch" if "ME" in x else "General Branch")
    return df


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
        <p>প্রতিবেদনের সময়কাল: নভেম্বর ০১–৩০ &nbsp;|&nbsp; উৎস: Regional Data.xlsx</p>
    </div>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# KPI কার্ডসমূহ (১ম সারি)
# ---------------------------------------------------
total_members = int(filtered_df["Member"].sum())
total_borrowers = int(filtered_df["Borrower"].sum())
total_savings = filtered_df["Savings"].sum()
total_outstanding = filtered_df["Outstanding"].sum()
total_due = filtered_df["Total Due"].sum()
avg_otr = filtered_df["OTR"].mean()
avg_par = filtered_df["PAR"].mean()
total_cash = filtered_df["Total Cash"].sum()
total_due_collection = filtered_df["Due Collection"].sum()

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
# ট্যাব ভিত্তিক ভিজ্যুয়ালাইজেশন
# ---------------------------------------------------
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
        fig_fin = px.bar(
            filtered_df,
            x="Branch Name",
            y=["Savings", "Outstanding"],
            barmode="group",
            title="ব্রাঞ্চ অনুযায়ী সঞ্চয় বনাম ঋণ স্থিতি (Savings vs Outstanding)",
            labels={"value": "টাকা (BDT)", "variable": "ক্যাটাগরি", "Branch Name": "ব্রাঞ্চ"},
            color_discrete_map={"Savings": "#10b981", "Outstanding": "#2563eb"},
            template="plotly_white"
        )
        fig_fin.update_layout(legend_title_text="", hovermode="x unified", height=400)
        st.plotly_chart(fig_fin, use_container_width=True)

    with col2:
        fig_pie = px.pie(
            filtered_df,
            names="Branch Name",
            values="Outstanding",
            hole=0.5,
            title="মোট ঋণ স্থিতিতে (Outstanding) ব্রাঞ্চের অংশ",
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        fig_pie.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig_pie, use_container_width=True)

    # সদস্য ও ঋণগ্রহীতা
    fig_mem = px.bar(
        filtered_df,
        x="Branch Name",
        y=["Member", "Borrower"],
        barmode="group",
        title="ব্রাঞ্চ অনুযায়ী সদস্য ও ঋণগ্রহীতার সংখ্যা",
        labels={"value": "সংখ্যা", "variable": "ধরন", "Branch Name": "ব্রাঞ্চ"},
        color_discrete_map={"Member": "#6366f1", "Borrower": "#f59e0b"},
        template="plotly_white"
    )
    fig_mem.update_layout(legend_title_text="", height=360)
    st.plotly_chart(fig_mem, use_container_width=True)

# --- TAB 2: বকেয়া ও ঝুঁকি (Due & Risk) ---
with tab2:
    col1, col2 = st.columns(2)

    with col1:
        fig_due = px.bar(
            filtered_df,
            x="Branch Name",
            y=["New Due", "Current Due", "Over Due"],
            barmode="stack",
            title="বকেয়ার ধরন অনুযায়ী ব্রাঞ্চভিত্তিক চিত্র",
            labels={"value": "টাকা (BDT)", "variable": "বকেয়ার ধরন", "Branch Name": "ব্রাঞ্চ"},
            color_discrete_map={
                "New Due": "#fbbf24",
                "Current Due": "#f97316",
                "Over Due": "#dc2626"
            },
            template="plotly_white"
        )
        fig_due.update_layout(legend_title_text="", height=400)
        st.plotly_chart(fig_due, use_container_width=True)

    with col2:
        fig_risk = go.Figure()
        fig_risk.add_trace(go.Bar(
            x=filtered_df["Branch Name"],
            y=filtered_df["OTR"],
            name="OTR (%)",
            marker_color="#10b981",
            text=filtered_df["OTR"].round(2),
            textposition="outside"
        ))
        fig_risk.add_trace(go.Bar(
            x=filtered_df["Branch Name"],
            y=filtered_df["PAR"],
            name="PAR (%)",
            marker_color="#ef4444",
            text=filtered_df["PAR"].round(2),
            textposition="outside"
        ))
        fig_risk.update_layout(
            title="ব্রাঞ্চ অনুযায়ী OTR (%) এবং PAR (%) তুলনা",
            barmode="group",
            yaxis_title="শতাংশ (%)",
            template="plotly_white",
            height=400
        )
        st.plotly_chart(fig_risk, use_container_width=True)

# --- TAB 3: ক্যাশ ও আদায় ---
with tab3:
    col1, col2 = st.columns(2)

    with col1:
        fig_cash = px.bar(
            filtered_df,
            x="Branch Name",
            y=["Cash at Hand", "Cash at Bank"],
            barmode="group",
            title="হাতে নগদ বনাম ব্যাংকে নগদ (Cash at Hand vs Bank)",
            labels={"value": "টাকা (BDT)", "variable": "খাত", "Branch Name": "ব্রাঞ্চ"},
            color_discrete_map={"Cash at Hand": "#f59e0b", "Cash at Bank": "#0ea5e9"},
            template="plotly_white"
        )
        fig_cash.update_layout(legend_title_text="", height=400)
        st.plotly_chart(fig_cash, use_container_width=True)

    with col2:
        fig_coll = px.bar(
            filtered_df.sort_values("Due Collection", ascending=True),
            x="Due Collection",
            y="Branch Name",
            orientation="h",
            title="বকেয়া আদায় (Due Collection)",
            labels={"Due Collection": "টাকা (BDT)", "Branch Name": "ব্রাঞ্চ"},
            color="Due Collection",
            color_continuous_scale="Teal",
            text_auto=",.0f",
            template="plotly_white"
        )
        fig_coll.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig_coll, use_container_width=True)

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