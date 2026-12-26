import io
import numpy as np
import openpyxl
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="12-Month Report Dashboard (No-Chart)",
    page_icon="📋",
    layout="wide",
)

MONTH_LABELS = [
    "Jul-26", "Aug-26", "Sep-26", "Oct-26", "Nov-26", "Dec-26",
    "Jan-27", "Feb-27", "Mar-27", "Apr-27", "May-27", "Jun-27",
]

LOWER_IS_BETTER = {"Due", "Total Due", "PAR", "Total Expense", "Savings Refund"}
RATE_COMPONENTS = {"OTR", "PAR"}


def _to_float(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)
    s = str(val).strip().replace(",", "")
    if s == "" or s == "-":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_input_sheet(file_bytes: bytes):
    """Parse 'ডাটা ইনপুট' (or Sheet2 fallback) and compute monthly totals + averages for OTR/PAR."""
    wb_val = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=True)
    wb_form = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=False)

    sheet_name = None
    for candidate in ["ডাটা ইনপুট", "Sheet2"]:
        if candidate in wb_val.sheetnames:
            sheet_name = candidate
            break
    if sheet_name is None:
        sheet_name = wb_val.sheetnames[-1]

    ws_v = wb_val[sheet_name]
    ws_f = wb_form[sheet_name]

    # Locate month blocks by 'Branch Name' in column B (col 2)
    blocks = []
    for r in range(1, ws_v.max_row + 1):
        b_val = ws_v.cell(r, 2).value
        if b_val and str(b_val).strip().lower() == "branch name":
            headers = {}
            for c in range(3, ws_v.max_column + 1):
                h = ws_v.cell(r, c).value
                if h is not None and str(h).strip() != "":
                    headers[c] = str(h).strip()

            branch_rows = []
            total_row = None
            for rr in range(r + 1, min(r + 20, ws_v.max_row + 1)):
                lbl = ws_v.cell(rr, 2).value
                if lbl is None:
                    continue
                lbl_s = str(lbl).strip().lower()
                if lbl_s == "total":
                    total_row = rr
                    break
                if lbl_s != "":
                    branch_rows.append(rr)

            month_date = ws_v.cell(r, 1).value
            blocks.append({
                "header_row": r,
                "month_date": month_date,
                "headers": headers,
                "branch_rows": branch_rows,
                "total_row": total_row,
            })

    if not blocks:
        raise ValueError("Could not find monthly 'Branch Name' blocks in the input sheet.")

    first_headers = blocks[0]["headers"]
    comp_cols = sorted(first_headers.keys())
    components = [first_headers[c] for c in comp_cols]

    # Build monthly summary matrix (components x 12 months)
    summary_data = {comp: [] for comp in components}
    branch_records = []

    for idx, blk in enumerate(blocks[:12]):
        m_label = MONTH_LABELS[idx] if idx < len(MONTH_LABELS) else f"M-{idx+1}"
        b_rows = blk["branch_rows"]
        t_row = blk["total_row"]

        for c in comp_cols:
            comp = first_headers[c]
            vals = [_to_float(ws_v.cell(br, c).value) for br in b_rows]
            clean_vals = [v for v in vals if not np.isnan(v)]

            if comp in RATE_COMPONENTS:
                # Average across branches (matches v8_3 / v8_4 requirement)
                val = float(np.mean(clean_vals)) if clean_vals else 0.0
            else:
                if t_row is not None:
                    tv = _to_float(ws_v.cell(t_row, c).value)
                    f_tv = ws_f.cell(t_row, c).value
                    # Use cached total if numeric; otherwise sum branches
                    if not np.isnan(tv) and not (isinstance(f_tv, str) and f_tv.startswith("=") and tv == 0 and clean_vals):
                        val = tv
                    else:
                        val = float(np.sum(clean_vals)) if clean_vals else 0.0
                else:
                    val = float(np.sum(clean_vals)) if clean_vals else 0.0

            summary_data[comp].append(val)

        for br in b_rows:
            rec = {"Month": m_label, "Branch": str(ws_v.cell(br, 2).value).strip()}
            for c in comp_cols:
                rec[first_headers[c]] = _to_float(ws_v.cell(br, c).value)
            branch_records.append(rec)

    cols_used = MONTH_LABELS[: len(blocks[:12])]
    summary_df = pd.DataFrame.from_dict(summary_data, orient="index", columns=cols_used)
    summary_df.index.name = "Component"

    # Also read optional Annual Target from 'মাসিক সারসংক্ষেপ' or 'Sheet1' if present
    targets = {}
    for s_name in ["মাসিক সারসংক্ষেপ", "Sheet1"]:
        if s_name in wb_val.sheetnames:
            ws_s = wb_val[s_name]
            for r in range(3, ws_s.max_row + 1):
                comp_name = ws_s.cell(r, 1).value
                tgt_val = _to_float(ws_s.cell(r, 15).value)
                if comp_name and not np.isnan(tgt_val):
                    targets[str(comp_name).strip()] = tgt_val
            break

    branches_df = pd.DataFrame(branch_records)
    return summary_df, targets, branches_df, sheet_name


def style_status(val):
    if "Better" in str(val):
        return "background-color: #D1FAE5; color: #065F46; font-weight: 600;"
    if "Worse" in str(val):
        return "background-color: #FEE2E2; color: #991B1B; font-weight: 600;"
    return "background-color: #F1F5F9; color: #475569;"


def style_signed_num(val):
    try:
        v = float(val)
    except (TypeError, ValueError):
        return ""
    if v > 0:
        return "color: #065F46; font-weight: 600;"
    if v < 0:
        return "color: #991B1B; font-weight: 600;"
    return "color: #475569;"


def main():
    st.title("📋 ১২ মাসের রিপোর্ট ড্যাশবোর্ড (গ্রাফ ছাড়া)")
    st.caption("Excel ফাইল আপলোড করলেই মাসিক সারসংক্ষেপ, অর্জনের হার, গ্রোথ % এবং মাস-ভিত্তিক তুলনা স্বয়ংক্রিয়ভাবে আপডেট হয়।")

    uploaded = st.file_uploader(
        "Excel ফাইল আপলোড করুন (.xlsx)",
        type=["xlsx"],
        help="ডাটা ইনপুট (বা Sheet2) সিটসহ যেকোনো সামঞ্জস্যপূর্ণ Excel ফাইল আপলোড করুন।",
    )

    default_path = "July26-June27_Report_Dashboard-v8_4_2.xlsx"
    file_bytes = None
    source_label = ""

    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        source_label = f"আপলোডকৃত ফাইল: {uploaded.name}"
    else:
        for fallback in [default_path, "July26-June27_Report_Dashboard-v8_4.xlsx"]:
            try:
                with open(fallback, "rb") as f:
                    file_bytes = f.read()
                source_label = f"ডিফল্ট ফাইল: {fallback}"
                break
            except FileNotFoundError:
                continue

    if file_bytes is None:
        st.warning("কোনো Excel ফাইল পাওয়া যায়নি। অনুগ্রহ করে একটি .xlsx ফাইল আপলোড করুন।")
        return

    try:
        summary_df, targets, branches_df, parsed_sheet = parse_input_sheet(file_bytes)
    except Exception as exc:
        st.error(f"ফাইল পার্স করতে সমস্যা হয়েছে: {exc}")
        return

    st.info(f"{source_label}  |  উৎস সিট: **{parsed_sheet}**  |  কম্পোনেন্ট: **{len(summary_df)}**")

    months = list(summary_df.columns)
    components = list(summary_df.index)

    # Sidebar controls (no charts anywhere)
    st.sidebar.header("ফিল্টার ও সেটিংস")
    base_month = st.sidebar.selectbox("Base Month (শুরুর মাস)", months, index=0)
    comp_month = st.sidebar.selectbox(
        "Compare Month (তুলনার মাস)",
        months,
        index=1 if len(months) > 1 else 0,
    )
    selected_comps = st.sidebar.multiselect(
        "কম্পোনেন্ট ফিল্টার",
        components,
        default=components,
    )
    if not selected_comps:
        selected_comps = components

    target_multiplier = st.sidebar.number_input(
        "ডিফল্ট টার্গেট মাল্টিপ্লায়ার (ফাইলে টার্গেট না থাকলে)",
        min_value=0.1,
        max_value=5.0,
        value=1.10,
        step=0.05,
    )

    # Compute Annual/12M Total or Avg, Target, Achievement %, Avg MoM Growth %
    summary_calc = summary_df.loc[selected_comps].copy()
    total_avg_12m = []
    target_vals = []
    ach_pcts = []
    avg_mom_pcts = []
    overall_growth_pcts = []

    for comp in selected_comps:
        row_vals = summary_df.loc[comp].values.astype(float)
        if comp in RATE_COMPONENTS:
            tot_val = float(np.nanmean(row_vals))
            tgt_val = targets.get(comp, 100.0 if comp == "OTR" else 20.0)
        else:
            tot_val = float(np.nansum(row_vals))
            tgt_val = targets.get(comp, tot_val * target_multiplier)

        ach = (tot_val / tgt_val) if tgt_val not in (0, None) and not np.isnan(tgt_val) else 0.0

        mom_diffs = []
        for i in range(1, len(row_vals)):
            prev = row_vals[i - 1]
            curr = row_vals[i]
            if prev != 0 and not np.isnan(prev) and not np.isnan(curr):
                mom_diffs.append((curr - prev) / abs(prev))
        avg_mom = float(np.mean(mom_diffs)) if mom_diffs else 0.0

        first_v, last_v = row_vals[0], row_vals[-1]
        ov_growth = ((last_v - first_v) / abs(first_v)) if first_v != 0 else 0.0

        total_avg_12m.append(tot_val)
        target_vals.append(tgt_val)
        ach_pcts.append(ach)
        avg_mom_pcts.append(avg_mom)
        overall_growth_pcts.append(ov_growth)

    # Top KPI row (text/numbers only, zero charts)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("মোট কম্পোনেন্ট", f"{len(selected_comps)}")
    k2.metric("গড় অর্জনের হার", f"{np.mean(ach_pcts) * 100:.1f}%")
    k3.metric("গড় মাসিক গ্রোথ (MoM)", f"{np.mean(avg_mom_pcts) * 100:+.1f}%")
    k4.metric(f"{comp_month} বনাম {base_month} গড় গ্রোথ", f"{np.mean(overall_growth_pcts) * 100:+.1f}%")

    tab1, tab2, tab3, tab4 = st.tabs([
        "মাস-ভিত্তিক তুলনা",
        "১২ মাসের ম্যাট্রিক্স",
        "অর্জনের হার ও পার্থক্য",
        "শাখাভিত্তিক ডাটা",
    ])

    with tab1:
        st.subheader(f"পাশাপাশি তুলনা: {base_month} বনাম {comp_month}")
        status_filter = st.radio(
            "ফলাফল ফিল্টার",
            ["সব", "Better (ভালো)", "Worse (মন্দ)", "Same (সমান)"],
            horizontal=True,
        )

        rows = []
        for comp in selected_comps:
            b_val = float(summary_df.loc[comp, base_month])
            c_val = float(summary_df.loc[comp, comp_month])
            diff = c_val - b_val
            pct = (diff / abs(b_val)) if b_val != 0 else 0.0
            if comp in LOWER_IS_BETTER:
                status = "Better (ভালো)" if diff < 0 else ("Worse (মন্দ)" if diff > 0 else "Same (সমান)")
            else:
                status = "Better (ভালো)" if diff > 0 else ("Worse (মন্দ)" if diff < 0 else "Same (সমান)")
            direction = "▲ Higher" if diff > 0 else ("▼ Lower" if diff < 0 else "— Same")
            rows.append({
                "Component": comp,
                base_month: b_val,
                comp_month: c_val,
                "Difference (+/-)": diff,
                "Change (%)": pct * 100.0,
                "Result Status": status,
                "Direction": direction,
            })

        cmp_df = pd.DataFrame(rows)
        if status_filter != "সব":
            cmp_df = cmp_df[cmp_df["Result Status"] == status_filter]

        styled_cmp = cmp_df.style.format({
            base_month: "{:,.2f}",
            comp_month: "{:,.2f}",
            "Difference (+/-)": "{:+,.2f}",
            "Change (%)": "{:+.1f}%",
        }).map(style_status, subset=["Result Status"]).map(style_signed_num, subset=["Difference (+/-)", "Change (%)"])
        st.dataframe(styled_cmp, use_container_width=True, hide_index=True)

    with tab2:
        st.subheader("১২ মাসের সারসংক্ষেপ (OTR ও PAR শাখাভিত্তিক গড়)")
        disp_sum = summary_calc.copy()
        disp_sum["Total / Avg (12M)"] = total_avg_12m
        disp_sum["Target"] = target_vals
        disp_sum["Achievement %"] = [a * 100.0 for a in ach_pcts]
        disp_sum["Avg MoM Growth %"] = [g * 100.0 for g in avg_mom_pcts]

        fmt_map = {m: "{:,.2f}" for m in months}
        fmt_map.update({
            "Total / Avg (12M)": "{:,.2f}",
            "Target": "{:,.2f}",
            "Achievement %": "{:.1f}%",
            "Avg MoM Growth %": "{:+.1f}%",
        })
        st.dataframe(disp_sum.style.format(fmt_map), use_container_width=True)

    with tab3:
        st.subheader("মাস-ভিত্তিক অর্জনের হার (%) ও সংখ্যায় কম/বেশি (+/-)")
        monthly_tgt = pd.Series(target_vals, index=selected_comps) / 12.0
        ach_matrix = summary_calc.div(monthly_tgt, axis=0) * 100.0
        st.markdown("**১. মাসিক অর্জনের হার (%)**")
        st.dataframe(ach_matrix.style.format("{:.1f}%"), use_container_width=True)

        diff_matrix = pd.DataFrame(index=selected_comps)
        diff_matrix[f"{months[0]} (Base)"] = summary_calc[months[0]]
        for i in range(1, len(months)):
            diff_matrix[f"{months[i]} vs {months[i-1]}"] = summary_calc[months[i]] - summary_calc[months[i - 1]]
        st.markdown("**২. সংখ্যায় কম/বেশি (MoM Difference)**")
        st.dataframe(
            diff_matrix.style.format("{:+,.2f}").map(style_signed_num),
            use_container_width=True,
        )

    with tab4:
        st.subheader("শাখাভিত্তিক ডাটা (ডাটা ইনপুট থেকে সংগৃহীত)")
        if not branches_df.empty:
            branch_filter = st.multiselect(
                "শাখা নির্বাচন",
                sorted(branches_df["Branch"].dropna().unique()),
                default=sorted(branches_df["Branch"].dropna().unique()),
            )
            month_filter = st.multiselect("মাস নির্বাচন", months, default=months)
            filtered_b = branches_df[
                branches_df["Branch"].isin(branch_filter) & branches_df["Month"].isin(month_filter)
            ]
            st.dataframe(filtered_b, use_container_width=True, hide_index=True)
        else:
            st.write("শাখাভিত্তিক রেকর্ড পাওয়া যায়নি।")


if __name__ == "__main__":
    main()
