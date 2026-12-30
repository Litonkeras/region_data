import io
import pandas as pd
import streamlit as st
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import CellIsRule

st.set_page_config(
    page_title="Monthly Progress Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📊 Monthly Progress & Achievement Dashboard")
st.caption("যেকোনো মাসের Excel রিপোর্ট আপলোড করুন এবং আগের মাসের সাথে বর্তমান মাসের অগ্রগতি ও অর্জনের হার (%) দেখুন।")

with st.sidebar:
    st.header("📂 Data Input")
    uploaded_file = st.file_uploader(
        "Excel ফাইল আপলোড করুন (.xlsx / .xls)",
        type=["xlsx", "xls"]
    )
    st.markdown("---")
    st.markdown(
        "**নোট:** আপলোড করা ফাইলের ডেটা ফরম্যাট `Total Monthly Progress Report.xlsx`-এর মতো হলে "
        "সব কলাম স্বয়ংক্রিয়ভাবে রিড হবে।"
    )


def parse_report_excel(file_obj, sheet_name):
    raw_df = pd.read_excel(file_obj, sheet_name=sheet_name, header=None)

    # Find first data row (where column 0 has a branch name and col 1 is numeric)
    start_row = None
    for idx in range(len(raw_df)):
        val0 = raw_df.iloc[idx, 0]
        val1 = raw_df.iloc[idx, 1]
        if pd.notna(val0) and str(val0).strip() not in ("", "Branch", "NaN", "TOTAL", "Total"):
            if pd.notna(pd.to_numeric(val1, errors="coerce")):
                start_row = idx
                break

    if start_row is None:
        return None

    rows = []
    for i in range(start_row, len(raw_df)):
        row = raw_df.iloc[i]
        branch = row[0]
        if pd.isna(branch):
            # Stop at Total row (where Branch is NaN)
            break
        branch_str = str(branch).strip()
        if branch_str.upper() in ("TOTAL", "GRAND TOTAL"):
            break

        def num(col_idx):
            if col_idx >= len(row):
                return 0.0
            v = pd.to_numeric(row[col_idx], errors="coerce")
            return 0.0 if pd.isna(v) else float(v)

        rows.append({
            "Branch": branch_str,
            "Mem_Prev": num(1),
            "Mem_Curr": num(2),
            "Mem_In": num(4),
            "Mem_Out": num(5),
            "Sav_Prev": num(7),
            "Sav_Curr": num(8),
            "LoanOS_Prev": num(10),
            "LoanOS_Curr": num(11),
            "LoanNo_Prev": num(13),
            "LoanNo_Curr": num(14),
            "BorNo_Prev": num(16),
            "BorNo_Curr": num(17),
            "DueCurr_Amt_Prev": num(20),
            "DueExp_Amt_Prev": num(22),
            "DueTot_Amt_Prev": num(24),
            "DueCurr_Amt_Curr": num(26),
            "DueExp_Amt_Curr": num(28),
            "DueTot_Amt_Curr": num(30),
            "OTR_Curr": num(37),
            "PAR_Curr": num(38),
        })

    return pd.DataFrame(rows)


def pct_rate(curr, prev):
    if prev == 0:
        return 0.0
    return ((curr - prev) / prev) * 100.0


def style_change(val, reverse=False):
    if pd.isna(val) or val == 0:
        return ""
    if not reverse:
        if val > 0:
            return "background-color: #E6F4EA; color: #137333; font-weight: bold;"
        return "background-color: #FCE8E6; color: #C5221F; font-weight: bold;"
    else:
        if val < 0:
            return "background-color: #E6F4EA; color: #137333; font-weight: bold;"
        return "background-color: #FCE8E6; color: #C5221F; font-weight: bold;"


def build_excel_download(df):
    wb = Workbook()
    ws = wb.active
    ws.title = "Dashboard"

    navy = "1B365D"
    teal = "2E6B62"
    border_c = "D0D7DE"
    thin = Side(style="thin", color=border_c)
    border_all = Border(left=thin, right=thin, top=thin, bottom=thin)

    headers = [
        "Branch",
        "Mem Prev", "Mem Curr", "Mem Change", "Mem Rate (%)",
        "Savings Prev", "Savings Curr", "Sav Change", "Sav Rate (%)",
        "Loan OS Prev", "Loan OS Curr", "Loan Change", "Loan Rate (%)",
        "Bor Prev", "Bor Curr", "Bor Change", "Bor Rate (%)",
        "Due Prev", "Due Curr", "Due Change", "Due Rate (%)",
        "OTR Curr (%)", "PAR Curr (%)"
    ]
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        c = ws.cell(row=1, column=col_idx)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill(start_color=navy if col_idx <= 13 else teal, fill_type="solid")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border_all

    for r_idx, row in df.iterrows():
        excel_r = r_idx + 2
        vals = [
            row["Branch"],
            row["Mem_Prev"], row["Mem_Curr"], f"=C{excel_r}-B{excel_r}", f"=IFERROR((C{excel_r}-B{excel_r})/B{excel_r},0)",
            row["Sav_Prev"], row["Sav_Curr"], f"=G{excel_r}-F{excel_r}", f"=IFERROR((G{excel_r}-F{excel_r})/F{excel_r},0)",
            row["LoanOS_Prev"], row["LoanOS_Curr"], f"=K{excel_r}-J{excel_r}", f"=IFERROR((K{excel_r}-J{excel_r})/J{excel_r},0)",
            row["BorNo_Prev"], row["BorNo_Curr"], f"=O{excel_r}-N{excel_r}", f"=IFERROR((O{excel_r}-N{excel_r})/N{excel_r},0)",
            row["DueTot_Amt_Prev"], row["DueTot_Amt_Curr"], f"=S{excel_r}-R{excel_r}", f"=IFERROR((S{excel_r}-R{excel_r})/R{excel_r},0)",
            row["OTR_Curr"] / 100.0, row["PAR_Curr"] / 100.0
        ]
        ws.append(vals)
        for col_idx in range(1, len(vals) + 1):
            c = ws.cell(row=excel_r, column=col_idx)
            c.border = border_all
            if col_idx in (5, 9, 13, 17, 21):
                c.number_format = "+0.00%;-0.00%;0.00%"
            elif col_idx in (22, 23):
                c.number_format = "0.00%"
            elif col_idx > 1:
                c.number_format = "#,##0"

    last_data_r = len(df) + 1
    green_fill = PatternFill(start_color="E6F4EA", fill_type="solid")
    red_fill = PatternFill(start_color="FCE8E6", fill_type="solid")
    green_rule = CellIsRule(operator="greaterThan", formula=["0"], fill=green_fill, font=Font(color="137333", bold=True))
    red_rule = CellIsRule(operator="lessThan", formula=["0"], fill=red_fill, font=Font(color="C5221F", bold=True))

    for rng in [f"D2:E{last_data_r}", f"H2:I{last_data_r}", f"L2:M{last_data_r}", f"P2:Q{last_data_r}"]:
        ws.conditional_formatting.add(rng, green_rule)
        ws.conditional_formatting.add(rng, red_rule)

    ws.conditional_formatting.add(
        f"T2:U{last_data_r}",
        CellIsRule(operator="greaterThan", formula=["0"], fill=red_fill, font=Font(color="C5221F", bold=True))
    )
    ws.conditional_formatting.add(
        f"T2:U{last_data_r}",
        CellIsRule(operator="lessThan", formula=["0"], fill=green_fill, font=Font(color="137333", bold=True))
    )

    for col_idx in range(1, len(headers) + 1):
        ws.column_dimensions[get_column_letter(col_idx)].width = 22 if col_idx == 1 else 14

    output = io.BytesIO()
    wb.save(output)
    output.seek(0)
    return output


if uploaded_file is not None:
    xls = pd.ExcelFile(uploaded_file)
    sheet_choice = st.sidebar.selectbox("শিট নির্বাচন করুন (Select Sheet)", xls.sheet_names)
    df = parse_report_excel(uploaded_file, sheet_choice)

    if df is None or df.empty:
        st.error("এই শিটে প্রত্যাশিত ফরম্যাটে ডেটা পাওয়া যায়নি। অনুগ্রহ করে সঠিক শিট বা ফাইল আপলোড করুন।")
    else:
        # KPI Cards
        tot_mem_prev, tot_mem_curr = df["Mem_Prev"].sum(), df["Mem_Curr"].sum()
        tot_sav_prev, tot_sav_curr = df["Sav_Prev"].sum(), df["Sav_Curr"].sum()
        tot_loan_prev, tot_loan_curr = df["LoanOS_Prev"].sum(), df["LoanOS_Curr"].sum()
        tot_bor_prev, tot_bor_curr = df["BorNo_Prev"].sum(), df["BorNo_Curr"].sum()
        tot_due_prev, tot_due_curr = df["DueTot_Amt_Prev"].sum(), df["DueTot_Amt_Curr"].sum()
        avg_otr = df["OTR_Curr"].mean()
        avg_par = df["PAR_Curr"].mean()

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("মোট সদস্য", f"{tot_mem_curr:,.0f}", f"{pct_rate(tot_mem_curr, tot_mem_prev):+.2f}%")
        c2.metric("সঞ্চয় স্থিতি", f"{tot_sav_curr:,.0f}", f"{pct_rate(tot_sav_curr, tot_sav_prev):+.2f}%")
        c3.metric("ঋণ স্থিতি", f"{tot_loan_curr:,.0f}", f"{pct_rate(tot_loan_curr, tot_loan_prev):+.2f}%")
        c4.metric("সক্রিয় ঋণগ্রহীতা", f"{tot_bor_curr:,.0f}", f"{pct_rate(tot_bor_curr, tot_bor_prev):+.2f}%")
        c5.metric("মোট বকেয়া", f"{tot_due_curr:,.0f}", f"{pct_rate(tot_due_curr, tot_due_prev):+.2f}%", delta_color="inverse")
        c6.metric("গড় OTR / PAR", f"{avg_otr:.2f}%", f"PAR: {avg_par:.2f}%", delta_color="off")

        st.markdown("---")

        # Table 1: Core Portfolio
        st.subheader("1. শাখাভিত্তিক মূল অগ্রগতি (সদস্য, সঞ্চয় ও ঋণ স্থিতি)")
        t1 = pd.DataFrame({
            "Branch": df["Branch"],
            "Mem Prev": df["Mem_Prev"],
            "Mem Curr": df["Mem_Curr"],
            "Mem Change": df["Mem_Curr"] - df["Mem_Prev"],
            "Mem Rate (%)": df.apply(lambda r: pct_rate(r["Mem_Curr"], r["Mem_Prev"]), axis=1),
            "Sav Prev": df["Sav_Prev"],
            "Sav Curr": df["Sav_Curr"],
            "Sav Change": df["Sav_Curr"] - df["Sav_Prev"],
            "Sav Rate (%)": df.apply(lambda r: pct_rate(r["Sav_Curr"], r["Sav_Prev"]), axis=1),
            "Loan OS Prev": df["LoanOS_Prev"],
            "Loan OS Curr": df["LoanOS_Curr"],
            "Loan Change": df["LoanOS_Curr"] - df["LoanOS_Prev"],
            "Loan Rate (%)": df.apply(lambda r: pct_rate(r["LoanOS_Curr"], r["LoanOS_Prev"]), axis=1),
        })

        styled_t1 = (
            t1.style
            .format({
                "Mem Prev": "{:,.0f}", "Mem Curr": "{:,.0f}", "Mem Change": "{:+,.0f}", "Mem Rate (%)": "{:+.2f}%",
                "Sav Prev": "{:,.0f}", "Sav Curr": "{:,.0f}", "Sav Change": "{:+,.0f}", "Sav Rate (%)": "{:+.2f}%",
                "Loan OS Prev": "{:,.0f}", "Loan OS Curr": "{:,.0f}", "Loan Change": "{:+,.0f}", "Loan Rate (%)": "{:+.2f}%",
            })
            .map(lambda v: style_change(v, reverse=False), subset=["Mem Change", "Mem Rate (%)", "Sav Change", "Sav Rate (%)", "Loan Change", "Loan Rate (%)"])
        )
        st.dataframe(styled_t1, use_container_width=True, hide_index=True)

        # Table 2: Borrowers, Due & Quality
        st.subheader("2. ঋণগ্রহীতা, মোট বকেয়া ও পোর্টফোলিও মান (OTR / PAR)")
        t2 = pd.DataFrame({
            "Branch": df["Branch"],
            "Bor Prev": df["BorNo_Prev"],
            "Bor Curr": df["BorNo_Curr"],
            "Bor Change": df["BorNo_Curr"] - df["BorNo_Prev"],
            "Bor Rate (%)": df.apply(lambda r: pct_rate(r["BorNo_Curr"], r["BorNo_Prev"]), axis=1),
            "Due Prev": df["DueTot_Amt_Prev"],
            "Due Curr": df["DueTot_Amt_Curr"],
            "Due Change": df["DueTot_Amt_Curr"] - df["DueTot_Amt_Prev"],
            "Due Rate (%)": df.apply(lambda r: pct_rate(r["DueTot_Amt_Curr"], r["DueTot_Amt_Prev"]), axis=1),
            "OTR Curr (%)": df["OTR_Curr"],
            "PAR Curr (%)": df["PAR_Curr"],
        })

        styled_t2 = (
            t2.style
            .format({
                "Bor Prev": "{:,.0f}", "Bor Curr": "{:,.0f}", "Bor Change": "{:+,.0f}", "Bor Rate (%)": "{:+.2f}%",
                "Due Prev": "{:,.0f}", "Due Curr": "{:,.0f}", "Due Change": "{:+,.0f}", "Due Rate (%)": "{:+.2f}%",
                "OTR Curr (%)": "{:.2f}%", "PAR Curr (%)": "{:.2f}%",
            })
            .map(lambda v: style_change(v, reverse=False), subset=["Bor Change", "Bor Rate (%)"])
            .map(lambda v: style_change(v, reverse=True), subset=["Due Change", "Due Rate (%)"])
        )
        st.dataframe(styled_t2, use_container_width=True, hide_index=True)

        # Download processed Excel
        excel_bytes = build_excel_download(df)
        st.download_button(
            label="📥 ড্যাশবোর্ড Excel ফাইল হিসেবে ডাউনলোড করুন",
            data=excel_bytes,
            file_name="Generated_Monthly_Progress_Dashboard.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
else:
    st.info("👈 শুরু করতে বাম পাশের সাইডবার থেকে আপনার **Total Monthly Progress Report.xlsx** বা অন্য যেকোনো মাসের Excel ফাইল আপলোড করুন।")
