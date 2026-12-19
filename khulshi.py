import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# পেজ কনফিগারেশন
st.set_page_config(page_title="Branch Performance & Prediction Dashboard", layout="wide")
st.title("📊 শাখাভিত্তিক পারফরম্যান্স ও প্রিডিকশন ড্যাশবোর্ড")

# ডেমো ডেটা জেনারেটর (যদি CSV আপলোড না করা হয়)
@st.cache_data
def load_sample_data():
    np.random.seed(42)
    dates = pd.date_range(start="2025-01-01", periods=12, freq="ME")
    branches = {
        "চট্টগ্রাম": (22.3569, 91.7832),
        "ঢাকা": (23.8103, 90.4125),
        "সিলেট": (24.8949, 91.8687),
        "খুলনা": (22.8456, 89.5403),
    }
    rows = []
    for branch, (lat, lon) in branches.items():
        base = np.random.randint(400, 700)
        trend = np.random.randint(15, 45)
        for i, d in enumerate(dates):
            value = base + i * trend + np.random.randint(-40, 40)
            rows.append({
                "Date": d,
                "Branch": branch,
                "Performance": value,
                "lat": lat,
                "lon": lon
            })
    return pd.DataFrame(rows)

# সাইডবার: CSV আপলোড ও ফিল্টার
st.sidebar.header("⚙️ কন্ট্রোল ও ফিল্টার")
uploaded_file = st.sidebar.file_uploader("আপনার CSV ফাইল আপলোড করুন", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
    st.sidebar.success("CSV ফাইল সফলভাবে লোড হয়েছে!")
else:
    df = load_sample_data()
    st.sidebar.info("ডেমো ডেটা দেখানো হচ্ছে। চাইলে নিজের CSV ফাইল আপলোড করুন।")

# শাখা ফিল্টার
if "Branch" in df.columns:
    branch_list = ["সব শাখা"] + sorted(df["Branch"].unique().tolist())
    selected_branch = st.sidebar.selectbox("শাখা নির্বাচন করুন", branch_list)
else:
    st.error("ডেটাসেটে 'Branch' কলামটি পাওয়া যায়নি।")
    st.stop()

# প্রিডিকশন সময়সীমা
months_ahead = st.sidebar.slider("কত মাসের প্রিডিকশন দেখতে চান?", min_value=1, max_value=12, value=6)

if selected_branch != "সব শাখা":
    filtered_df = df[df["Branch"] == selected_branch].copy()
else:
    filtered_df = df.copy()

# মূল মেট্রিকস (KPIs)
col1, col2, col3 = st.columns(3)
col1.metric("মোট পারফরম্যান্স", f"{filtered_df['Performance'].sum():,.0f}")
col2.metric("গড় পারফরম্যান্স", f"{filtered_df['Performance'].mean():,.1f}")
col3.metric("নির্বাচিত শাখা", selected_branch)

# ট্যাব বিভাজন
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 পারফরম্যান্স ও লাইন চার্ট",
    "🔮 প্রিডিকশন (Forecasting)",
    "🗺️ ম্যাপ লোকেশন",
    "🌊 3D Sine Wave"
])

# --- ট্যাব ১: পারফরম্যান্স ও লাইন চার্ট ---
with tab1:
    st.subheader("শাখাভিত্তিক পারফরম্যান্স ট্রেন্ড")
    if "Date" in filtered_df.columns:
        chart_data = filtered_df.groupby("Date")["Performance"].sum().reset_index().set_index("Date")
        st.line_chart(chart_data)
    st.dataframe(filtered_df.head(20), use_container_width=True)

# --- ট্যাব ২: প্রিডিকশন (Linear Regression) ---
with tab2:
    st.subheader(f"আগামী {months_ahead} মাসের পারফরম্যান্স প্রিডিকশন ({selected_branch})")

    if "Date" in filtered_df.columns and len(filtered_df) >= 2:
        ts = filtered_df.groupby("Date")["Performance"].sum().reset_index().sort_values("Date")
        ts["TimeIndex"] = np.arange(len(ts))

        # মডেল ট্রেনিং
        X = ts[["TimeIndex"]]
        y = ts["Performance"]
        model = LinearRegression()
        model.fit(X, y)

        # ভবিষ্যৎ ডেট ও প্রিডিকশন
        last_date = ts["Date"].max()
        future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=months_ahead, freq="ME")
        future_index = np.arange(len(ts), len(ts) + months_ahead).reshape(-1, 1)
        future_preds = model.predict(future_index)

        pred_df = pd.DataFrame({
            "Date": future_dates,
            "Actual": np.nan,
            "Predicted": np.round(future_preds, 2)
        })

        actual_df = pd.DataFrame({
            "Date": ts["Date"],
            "Actual": ts["Performance"],
            "Predicted": np.round(model.predict(X), 2)
        })

        combined_df = pd.concat([actual_df, pred_df], ignore_index=True)

        # চার্ট প্রদর্শন
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(actual_df["Date"], actual_df["Actual"], marker="o", label="বাস্তব ডেটা (Actual)", color="#1f77b4")
        ax.plot(combined_df["Date"], combined_df["Predicted"], linestyle="--", marker="x", label="প্রিডিকশন (Predicted)", color="#ff7f0e")
        ax.set_xlabel("তারিখ")
        ax.set_ylabel("পারফরম্যান্স")
        ax.set_title("বাস্তব পারফরম্যান্স বনাম ভবিষ্যৎ প্রিডিকশন")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

        # প্রিডিকশন টেবিল ও ডাউনলোড
        st.write("**প্রিডিক্টেড মানসমূহ:**")
        st.dataframe(pred_df[["Date", "Predicted"]], use_container_width=True)

        csv_out = pred_df[["Date", "Predicted"]].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 প্রিডিকশন রিপোর্ট ডাউনলোড করুন (CSV)",
            data=csv_out,
            file_name=f"prediction_{selected_branch}.csv",
            mime="text/csv"
        )
    else:
        st.warning("প্রিডিকশনের জন্য ডেটাসেটে অন্তত ২টি তারিখের 'Date' ও 'Performance' ডেটা প্রয়োজন।")

# --- ট্যাব ৩: ম্যাপ লোকেশন ---
with tab3:
    st.subheader("শাখাসমূহের ভৌগোলিক অবস্থান")
    if "lat" in filtered_df.columns and "lon" in filtered_df.columns:
        map_data = filtered_df[["lat", "lon"]].drop_duplicates()
        st.map(map_data)
    else:
        st.info("ম্যাপ দেখানোর জন্য CSV ফাইলে 'lat' এবং 'lon' কলাম দুটি থাকতে হবে।")

# --- ট্যাব ৪: 3D Sine Wave ---
with tab4:
    st.subheader("Matplotlib-ভিত্তিক 3D Sine Wave")
    freq = st.slider("Wave Frequency", 0.5, 3.0, 1.0, 0.1)
    x = np.linspace(-5, 5, 50)
    y = np.linspace(-5, 5, 50)
    X_mesh, Y_mesh = np.meshgrid(x, y)
    Z_mesh = np.sin(freq * np.sqrt(X_mesh**2 + Y_mesh**2))

    fig3d = plt.figure(figsize=(8, 5))
    ax3d = fig3d.add_subplot(111, projection="3d")
    surf = ax3d.plot_surface(X_mesh, Y_mesh, Z_mesh, cmap="viridis", edgecolor="none")
    fig3d.colorbar(surf, shrink=0.5, aspect=5)
    ax3d.set_title("3D Sine Wave Visualization")
    st.pyplot(fig3d)
