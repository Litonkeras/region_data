import io
import re
import pandas as pd
import pdfplumber
import streamlit as st

st.set_page_config(
    page_title="PDF Data Viewer Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📄 Universal PDF Data Viewer Dashboard")
st.caption("যেকোনো PDF ফাইল আপলোড করুন — এর ভেতরের সব টেক্সট, টেবিল এবং সংখ্যাসূচক তথ্য সহজেই দেখুন, সার্চ করুন ও CSV/Excel হিসেবে ডাউনলোড করুন।")

with st.sidebar:
    st.header("📂 PDF Upload")
    uploaded_pdf = st.file_uploader("PDF ফাইল নির্বাচন করুন (.pdf)", type=["pdf"])
    extract_mode = st.radio(
        "টেবিল রিডিং মোড",
        ["Lines (দাগযুক্ত টেবিল)", "Text (দাগহীন/স্পেস-ভিত্তিক)", "Auto (উভয়ই চেষ্টা)"],
        index=2
    )
    st.markdown("---")
    st.markdown("যেকোনো ধরনের PDF (রিপোর্ট, বিল, স্টেটমেন্ট, তালিকা) আপলোড করে পৃষ্ঠাভিত্তিক ডেটা দেখতে পারবেন।")


def extract_pdf_content(file_bytes, mode):
    pages_data = []
    all_table_rows = []

    def run_tables(page, settings):
        tables = page.extract_tables(settings) if settings else page.extract_tables()
        rows = []
        for t_idx, table in enumerate(tables or []):
            for r_idx, row in enumerate(table):
                if row and any(c is not None and str(c).strip() != "" for c in row):
                    cleaned = [str(c).replace("\n", " ").strip() if c is not None else "" for c in row]
                    rows.append((t_idx + 1, r_idx + 1, cleaned))
        return rows

    lines_settings = {"vertical_strategy": "lines", "horizontal_strategy": "lines", "snap_tolerance": 3}
    text_settings = {"vertical_strategy": "text", "horizontal_strategy": "text", "snap_tolerance": 4}

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        total_pages = len(pdf.pages)
        for p_idx, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if mode == "Lines (দাগযুক্ত টেবিল)":
                p_tables = run_tables(page, lines_settings)
            elif mode == "Text (দাগহীন/স্পেস-ভিত্তিক)":
                p_tables = run_tables(page, text_settings)
            else:
                p_tables = run_tables(page, lines_settings)
                if not p_tables:
                    p_tables = run_tables(page, text_settings)

            pages_data.append({
                "page": p_idx,
                "text": text,
                "tables": p_tables
            })

            for t_no, r_no, cells in p_tables:
                all_table_rows.append({"Page": p_idx, "Table": t_no, "Row": r_no, "Cells": cells})

    return total_pages, pages_data, all_table_rows


def tables_to_dataframe(table_rows):
    if not table_rows:
        return pd.DataFrame()
    max_cols = max(len(r["Cells"]) for r in table_rows)
    records = []
    for r in table_rows:
        rec = {"Page": r["Page"], "Table": r["Table"]}
        for c_i in range(max_cols):
            rec[f"Col {c_i + 1}"] = r["Cells"][c_i] if c_i < len(r["Cells"]) else ""
        records.append(rec)
    return pd.DataFrame(records)


def extract_numbers_summary(pages_data):
    num_pattern = re.compile(r"(?<!\w)[+-]?\d[\d,]*(?:\.\d+)?%?")
    items = []
    for p in pages_data:
        for line in p["text"].splitlines():
            matches = num_pattern.findall(line)
            if matches:
                items.append({
                    "Page": p["page"],
                    "Line": line.strip(),
                    "Numbers Found": ", ".join(matches)
                })
    return pd.DataFrame(items)


if uploaded_pdf is not None:
    file_bytes = uploaded_pdf.getvalue()
    total_pages, pages_data, all_table_rows = extract_pdf_content(file_bytes, extract_mode)
    df_tables = tables_to_dataframe(all_table_rows)

    # KPI Summary
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("মোট পৃষ্ঠা", total_pages)
    k2.metric("টেবিলের সারি", len(df_tables))
    total_chars = sum(len(p["text"]) for p in pages_data)
    k3.metric("মোট টেক্সট ক্যারেক্টার", f"{total_chars:,}")
    k4.metric("ফাইলের সাইজ", f"{len(file_bytes) / 1024:.1f} KB")

    # Page filter & search
    f1, f2 = st.columns([1, 2])
    with f1:
        page_options = ["সব পৃষ্ঠা (All Pages)"] + [f"Page {i}" for i in range(1, total_pages + 1)]
        selected_page = st.selectbox("পৃষ্ঠা ফিল্টার", page_options)
    with f2:
        search_q = st.text_input("🔍 যেকোনো শব্দ বা সংখ্যা দিয়ে খুঁজুন (Search)", "").strip()

    tab1, tab2, tab3 = st.tabs(["📊 Extracted Tables", "📝 Full Text View", "🔢 Detected Numbers"])

    with tab1:
        if df_tables.empty:
            st.warning("এই PDF-এ কোনো স্ট্রাকচার্ড টেবিল পাওয়া যায়নি। বাম পাশ থেকে **Text (দাগহীন/স্পেস-ভিত্তিক)** মোড চেষ্টা করুন অথবা **Full Text View** ট্যাব দেখুন।")
        else:
            view_df = df_tables.copy()
            if selected_page != "সব পৃষ্ঠা (All Pages)":
                p_num = int(selected_page.replace("Page ", ""))
                view_df = view_df[view_df["Page"] == p_num]
            if search_q:
                mask = view_df.apply(lambda r: search_q.lower() in " ".join(str(v) for v in r.values).lower(), axis=1)
                view_df = view_df[mask]

            st.dataframe(view_df, use_container_width=True, hide_index=True)

            c_dl1, c_dl2 = st.columns(2)
            with c_dl1:
                csv_data = view_df.to_csv(index=False).encode("utf-8-sig")
                st.download_button("📥 টেবিল CSV হিসেবে ডাউনলোড", csv_data, "pdf_extracted_tables.csv", "text/csv")
            with c_dl2:
                excel_buf = io.BytesIO()
                with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
                    view_df.to_excel(writer, index=False, sheet_name="PDF_Tables")
                excel_buf.seek(0)
                st.download_button(
                    "📥 টেবিল Excel (.xlsx) হিসেবে ডাউনলোড",
                    excel_buf,
                    "pdf_extracted_tables.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )

    with tab2:
        for p in pages_data:
            if selected_page != "সব পৃষ্ঠা (All Pages)" and selected_page != f"Page {p['page']}":
                continue
            txt = p["text"]
            if search_q and search_q.lower() not in txt.lower():
                continue
            with st.expander(f"পৃষ্ঠা {p['page']}", expanded=(total_pages == 1 or bool(search_q))):
                st.text_area(f"Page {p['page']} Text", txt, height=260, label_visibility="collapsed")

        combined_txt = "\n\n--- PAGE BREAK ---\n\n".join(f"[Page {p['page']}]\n{p['text']}" for p in pages_data)
        st.download_button(
            "📥 সম্পূর্ণ টেক্সট (.txt) ডাউনলোড",
            combined_txt.encode("utf-8"),
            "pdf_extracted_text.txt",
            "text/plain"
        )

    with tab3:
        df_nums = extract_numbers_summary(pages_data)
        if df_nums.empty:
            st.info("কোনো সংখ্যাসূচক লাইন পাওয়া যায়নি।")
        else:
            if selected_page != "সব পৃষ্ঠা (All Pages)":
                p_num = int(selected_page.replace("Page ", ""))
                df_nums = df_nums[df_nums["Page"] == p_num]
            if search_q:
                df_nums = df_nums[df_nums["Line"].str.contains(re.escape(search_q), case=False, na=False)]
            st.dataframe(df_nums, use_container_width=True, hide_index=True)
else:
    st.info("👈 শুরু করতে বাম পাশের সাইডবার থেকে যেকোনো **PDF ফাইল** আপলোড করুন।")
