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

st.set_page_config(
    page_title="SDI Multi-Branch & Staff MoM Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)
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


def fmt2(val) -> str:
    if val is None or pd.isna(val):
        return "-"
    return f"{float(val):,.2f}"


def flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            " ".join(
                str(x).strip()
                for x in col
                if str(x).strip() and not str(x).startswith("Unnamed")
            )
            for col in df.columns
        ]
    else:
        df.columns = [str(c).strip() for c in df.columns]
    return df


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


def extract_due_otr_par_smart(line: str, nums: list[float]):
    """
    PDF লাইন থেকে Total Due Current, OTR Curr এবং PAR Curr আলাদা করে।
    আগে শেষ ৩টি দশমিক সংখ্যা চেক করে; না মিললে সংখ্যার তালিকা থেকে অনুমান করে।
    """
    m = re.search(
        r"(?P<due>-?\d[\d,]*\.\d{2})\s+(?P<otr>\d{1,3}\.\d{2})\s+(?P<par>\d{1,3}\.\d{2})\s*$",
        line.strip(),
    )
    if m:
        return to_num(m.group("due")), float(m.group("otr")), float(m.group("par"))

    decimals = [to_num(x) for x in re.findall(r"-?\d[\d,]*\.\d{2}", line)]
    decimals = [x for x in decimals if not np.isnan(x)]

    otr = np.nan
    par = np.nan
    due = np.nan

    if len(decimals) >= 2 and 0 <= decimals[-1] <= 100 and 0 <= decimals[-2] <= 120:
        par = decimals[-1]
        otr = decimals[-2]
        if len(decimals) >= 3:
            due = decimals[-3]
    elif len(nums) >= 3:
        par = nums[-1] if 0 <= nums[-1] <= 100 else np.nan
        otr = nums[-2] if 0 <= nums[-2] <= 120 else np.nan
        due = nums[-3]

    return due, otr, par


def parse_sdi_pdf(file_bytes: bytes, file_name: str) -> tuple[dict, pd.DataFrame]:
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        text = "\n".join(p.extract_text() or "" for p in pdf.pages)

    m_branch = re.search(r"Branch Name & Code\s*:\s*(.+)", text)
    branch_name = m_branch.group(1).strip() if m_branch else file_name

    m_period = re.search(r"(\d{2}-\d{2}-\d{4}\s*(?:To|Το|to)\s*\d{2}-\d{2}-\d{4})", text)
    period = m_period.group(1).strip() if m_period else "Current Period"

    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines() if ln.strip()]
    fo_rows = []
    fo_pattern = re.compile(r"^(?:\d+\s+)?(\d{3,6})\s+(.+?)\s+(\d+)\s+(\d+)\s+(-?\d[\d,\.\s-]*)$")

    for ln in lines:
        low = ln.lower()
        if low.startswith(("total", "changes", "sl. no", "periodical", "branch name")):
            continue
        m = fo_pattern.match(ln)
        if m:
            code, name, mem_curr, mem_prev, rest = m.groups()
            clean_name = re.sub(r"\s+", " ", name).strip(" -|")
            if not clean_name or re.fullmatch(r"[\d\W]+", clean_name):
                continue
            nums = [to_num(x) for x in re.findall(r"-?\d[\d,]*\.\d{2}|-?\d+", rest)]
            nums = [x for x in nums if not np.isnan(x)]
            total_due_curr, otr, par = extract_due_otr_par_smart(ln, nums)
            if np.isnan(otr) and len(nums) >= 2:
                otr = nums[-2]
            if np.isnan(par) and len(nums) >= 1:
                par = nums[-1]
            if np.isnan(total_due_curr) and len(nums) >= 3 and abs(nums[-3]) < 100_000_000:
                total_due_curr = nums[-3]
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
                "Total_Due_Curr": total_due_curr,
                "OTR_Curr": otr,
                "PAR_Curr": par,
            })
        else:
            m_fb = re.match(r"^(?:\d+\s+)?(\d{3,6})\s+([A-Za-z][A-Za-z\s.\-']+?)\s+(-?\d[\d,\.\s-]*)$", ln)
            if m_fb:
                code, name, rest = m_fb.groups()
                nums = [to_num(x) for x in re.findall(r"-?\d[\d,]*\.\d{2}|-?\d+", rest)]
                nums = [x for x in nums if not np.isnan(x)]
                if len(nums) >= 4:
                    total_due_curr, otr, par = extract_due_otr_par_smart(ln, nums)
                    fo_rows.append({
                        "Branch": branch_name,
                        "Period": period,
                        "FO_Code": code,
                        "Field Officer Name": name.strip(),
                        "Staff_Label": f"{code} - {name.strip()}",
                        "Member_Prev": nums[0],
                        "Member_Curr": nums[1],
                        "Savings_Prev": nums[2] if len(nums) > 2 else np.nan,
                        "Savings_Curr": nums[3] if len(nums) > 3 else np.nan,
                        "Loan_Prev": nums[4] if len(nums) > 4 else np.nan,
                        "Loan_Curr": nums[5] if len(nums) > 5 else np.nan,
                        "Total_Due_Curr": total_due_curr if not np.isnan(total_due_curr) else (nums[-3] if len(nums) >= 3 else np.nan),
                        "OTR_Curr": otr if not np.isnan(otr) else (nums[-2] if len(nums) >= 2 else np.nan),
                        "PAR_Curr": par if not np.isnan(par) else nums[-1],
                    })

    return {"Branch": branch_name, "Period": period, "raw_text": text}, pd.DataFrame(fo_rows)


def read_tabular_dataframe(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    name_lower = file_name.lower()
    head = file_bytes[:512].lstrip()

    if name_lower.endswith(".csv"):
        return flatten_columns(pd.read_csv(io.BytesIO(file_bytes)))
    if name_lower.endswith(".tsv"):
        return flatten_columns(pd.read_csv(io.BytesIO(file_bytes), sep="\t"))

    if file_bytes.startswith(b"PK"):
        try:
            xl = pd.ExcelFile(io.BytesIO(file_bytes), engine="openpyxl")
            return flatten_columns(xl.parse(xl.sheet_names[0]))
        except Exception as exc:
            st.error(f"`{file_name}` (.xlsx) পড়া যায়নি: {exc}")
            return pd.DataFrame()

    if file_bytes.startswith(b"\xd0\xcf\x11\xe0"):
        try:
            xl = pd.ExcelFile(io.BytesIO(file_bytes), engine="xlrd")
            return flatten_columns(xl.parse(xl.sheet_names[0]))
        except Exception as exc:
            st.warning(f"`{file_name}` পুরোনো .xls ফরম্যাটে আছে; fallback চেষ্টা করা হচ্ছে ({exc})")

    if head.startswith((b"<html", b"<!doctype html", b"<table", b"<?xml", b"<ss:workbook", b"<workbook")):
        try:
            tables = pd.read_html(io.BytesIO(file_bytes))
            if tables:
                return flatten_columns(tables[0])
        except Exception:
            pass
        try:
            return flatten_columns(pd.read_xml(io.BytesIO(file_bytes)))
        except Exception:
            pass

    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin1"):
        try:
            sample = file_bytes[:4096].decode(enc, errors="ignore")
            if "\t" in sample or "," in sample or ";" in sample:
                return flatten_columns(pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python", encoding=enc))
        except Exception:
            continue

    st.error(f"`{file_name}` ফাইলটির ফরম্যাট শনাক্ত করা যায়নি। Excel/Calc-এ খুলে `.xlsx` বা `.csv` হিসেবে সেভ করুন।")
    return pd.DataFrame()


def parse_tabular_file(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    df = read_tabular_dataframe(file_bytes, file_name)
    if df.empty:
        return pd.DataFrame()

    header_idx = None
    for idx in range(min(12, len(df))):
        row_txt = " ".join(str(x).lower() for x in df.iloc[idx].tolist() if pd.notna(x))
        if any(k in row_txt for k in ["field officer", "officer name", "member", "savings", "loan", "otr", "par", "due", "overdue"]):
            header_idx = idx
            break
    if header_idx is not None and header_idx > 0:
        new_cols = [str(x).strip() for x in df.iloc[header_idx].tolist()]
        df = df.iloc[header_idx + 1 :].copy()
        df.columns = new_cols

    df = flatten_columns(df)

    col_branch = find_col(df, ["branch", "branchname", "branch name"])
    col_code = find_col(df, ["fieldofficercode", "focode", "fo code", "code", "pin"])
    col_name = find_col(df, ["fieldofficername", "fieldofficernam", "officername", "staffname", "fo name", "name"])
    col_mem_prev = find_col(df, ["memberprev", "prevmember", "memberprevious", "prev member"])
    col_mem_curr = find_col(df, ["membercurr", "currmember", "membercurrent", "curr member", "member"])
    col_sav_prev = find_col(df, ["savingsprev", "prevsavings", "savingsprevious", "prev savings"])
    col_sav_curr = find_col(df, ["savingscurr", "currsavings", "savingscurrent", "curr savings", "savings"])
    col_loan_prev = find_col(df, ["loanprev", "prevloan", "loanprevious", "prev loan"])
    col_loan_curr = find_col(df, ["loancurr", "outstandingcurrent", "loanoutstanding", "curr loan", "loan"])
    col_due = find_col(df, [
        "totalduecurrent", "totaldue", "total due", "duecurr", "due current",
        "overdue", "od", "total overdue", "due amount", "due",
    ])
    col_otr = find_col(df, ["otrcurr", "otr curr", "otr%", "otr %", "ontimerecovery", "otr"])
    col_par = find_col(df, ["parcurr", "par curr", "par%", "par %", "portfolioatrisk", "par"])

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

    bad_names = {"", "nan", "none", "unknown", "total", "grand total", "changes", "branch total"}
    out = out[~out["Field Officer Name"].str.lower().isin(bad_names)].copy()
    num_cols = ["Member_Prev", "Member_Curr", "Savings_Prev", "Savings_Curr", "Loan_Prev", "Loan_Curr", "Total_Due_Curr", "OTR_Curr", "PAR_Curr"]
    out = out[out[num_cols].notna().any(axis=1)].copy()
    out["Staff_Label"] = np.where(
        out["FO_Code"].str.len() > 0,
        out["FO_Code"] + " - " + out["Field Officer Name"],
        out["Field Officer Name"],
    )
    return out


def enrich_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Member_Diff"] = df["Member_Curr"] - df["Member_Prev"]
    df["Savings_Diff"] = (df["Savings_Curr"] - df["Savings_Prev"]).round(2)
    df["Savings_Growth_%"] = np.where(
        df["Savings_Prev"] > 0,
        ((df["Savings_Curr"] - df["Savings_Prev"]) / df["Savings_Prev"]) * 100,
        np.nan,
    ).round(2)
    df["Loan_Diff"] = (df["Loan_Curr"] - df["Loan_Prev"]).round(2)
    df["Loan_Growth_%"] = np.where(
        df["Loan_Prev"] > 0,
        ((df["Loan_Curr"] - df["Loan_Prev"]) / df["Loan_Prev"]) * 100,
        np.nan,
    ).round(2)
    df["OTR_Gap_pp"] = (df["OTR_Curr"] - 100.0).round(2)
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


def build_rule_based_summary(
    selected_branch: str,
    selected_staff_name: str,
    df_branch: pd.DataFrame,
    df_view: pd.DataFrame,
) -> str:
    mem_diff = df_view["Member_Diff"].sum()
    sav_diff = df_view["Savings_Diff"].sum()
    loan_diff = df_view["Loan_Diff"].sum()
    due_curr = df_view["Total_Due_Curr"].sum()
    otr_curr = df_view["OTR_Curr"].mean()
    par_curr = df_view["PAR_Curr"].mean()
    otr_gap = 100.0 - otr_curr if pd.notna(otr_curr) else 0.0

    if selected_staff_name != "সব স্টাফ (All Staff)":
        row = df_view.iloc[0]
        code_txt = f" ({row['FO_Code']})" if str(row.get("FO_Code", "")).strip() else ""
        staff_title = f"**{selected_staff_name}{code_txt}**"
        lines = [
            f"#### কর্মীভিত্তিক পরামর্শ — {staff_title} (শাখা: **{row['Branch']}**)",
            f"- **বর্তমান চিত্র:** OTR **{fmt2(otr_curr)}%** (ঘাটতি **{fmt2(otr_gap)} pp**), PAR **{fmt2(par_curr)}%**, Total Due Current **{fmt2(due_curr)}**।",
            f"- **পূর্ববর্তী বনাম বর্তমান:** সদস্য **{mem_diff:+.0f}**, সঞ্চয় **{sav_diff:+,.2f}**, ঋণস্থিতি **{loan_diff:+,.2f}**।",
        ]
        if pd.isna(otr_curr):
            lines.append(f"- **ডেটা নোট:** {staff_title}-এর OTR মান পাওয়া যায়নি; রিপোর্টের কলাম/PDF লাইন যাচাই করুন।")
        elif otr_curr < 85:
            lines.append(f"- **OTR উন্নতির করণীয়:** {staff_title}-এর কিস্তি আদায় কম; কেন্দ্রভিত্তিক ২ দিন আগে রিমাইন্ডার দিন এবং শাখা ব্যবস্থাপকের সাথে যৌথ মাঠ ভিজিট করুন।")
        elif otr_curr < 92:
            lines.append(f"- **OTR উন্নতির করণীয়:** {staff_title}কে অন্তত **৯২.০০%+** OTR-এ নিতে সাপ্তাহিক ওভারডিউ তালিকা আলাদা করে সকালের রুট প্ল্যানে রাখুন।")
        else:
            lines.append(f"- **OTR ধরে রাখার করণীয়:** {staff_title} ভালো অবস্থানে আছেন; এই ধারাবাহিকতা বজায় রেখে নতুন সদস্যের মান যাচাই করুন।")

        if pd.notna(par_curr) and par_curr > 25:
            lines.append(f"- **PAR কমানোর করণীয়:** {staff_title}-এর PAR ঝুঁকিপূর্ণ; ১৫ দিনের বিশেষ রিকভারি ড্রাইভ ও কেন্দ্র কমিটির মাধ্যমে ফলোআপ করুন।")
        elif pd.notna(par_curr) and par_curr > 15:
            lines.append(f"- **PAR কমানোর করণীয়:** {staff_title} যেন ২০.০০%-এর নিচে নামতে পারেন সেজন্য নতুন ঋণ ছাড়ার আগে কিস্তি শৃঙ্খলা যাচাই করুন।")

        target_gain = min(8.0, max(2.0, otr_gap * 0.5))
        lines.append(f"- **ভবিষ্যৎ পরিকল্পনা:** {staff_title}-এর পরবর্তী মাসের লক্ষ্য হোক OTR **+{target_gain:.2f} pp** বৃদ্ধি এবং PAR অন্তত **৩.০০–৫.০০ pp** কমানো।")
        return "\n".join(lines)

    if selected_branch != "সব শাখা (All Branches)":
        branch_title = f"**{selected_branch}**"
        worst_fo = df_branch.sort_values(["OTR_Curr", "PAR_Curr"], ascending=[True, False]).iloc[0]
        best_fo = df_branch.sort_values(["OTR_Curr", "PAR_Curr"], ascending=[False, True]).iloc[0]
        return "\n".join([
            f"#### শাখাভিত্তিক পরামর্শ — {branch_title} (সব স্টাফ)",
            f"- **সার্বিক চিত্র:** গড় OTR **{fmt2(otr_curr)}%** (ঘাটতি **{fmt2(otr_gap)} pp**), গড় PAR **{fmt2(par_curr)}%**, মোট বকেয়া **{fmt2(due_curr)}**।",
            f"- **সর্বোচ্চ নজরদারি প্রয়োজন:** **{worst_fo['Field Officer Name']}** (OTR {fmt2(worst_fo['OTR_Curr'])}%, PAR {fmt2(worst_fo['PAR_Curr'])}%)।",
            f"- **সেরা পারফরমার:** **{best_fo['Field Officer Name']}** (OTR {fmt2(best_fo['OTR_Curr'])}%, PAR {fmt2(best_fo['PAR_Curr'])}%)।",
            f"- **ভবিষ্যৎ পরিকল্পনা:** {branch_title}-এর পরবর্তী মাসে গড় OTR **>= 92.00%** লক্ষ্য রাখুন এবং সাপ্তাহিক বকেয়া রিভিউ করুন।",
        ])

    branch_rank = (
        df_branch.groupby("Branch", as_index=False)
        .agg(Avg_OTR=("OTR_Curr", "mean"), Avg_PAR=("PAR_Curr", "mean"), Total_Due=("Total_Due_Curr", "sum"))
        .sort_values(["Avg_OTR", "Avg_PAR"], ascending=[True, False])
    )
    weakest_branch = branch_rank.iloc[0]
    return "\n".join([
        "#### সামগ্রিক পরামর্শ — সব শাখা ও সব স্টাফ",
        f"- **সার্বিক চিত্র:** গড় OTR **{fmt2(otr_curr)}%** (ঘাটতি **{fmt2(otr_gap)} pp**), গড় PAR **{fmt2(par_curr)}%**, মোট বকেয়া **{fmt2(due_curr)}**।",
        f"- **সবচেয়ে দুর্বল শাখা:** **{weakest_branch['Branch']}** (গড় OTR {fmt2(weakest_branch['Avg_OTR'])}%, গড় PAR {fmt2(weakest_branch['Avg_PAR'])}%)।",
        "- **আঞ্চলিক করণীয়:** PAR ২০.০০%-এর বেশি থাকা শাখায় আলাদা রিকভারি টিম ও মাসিক FO কোচিং চালু করুন।",
    ])


# Upload Files
uploaded_files = st.file_uploader(
    "এক বা একাধিক PDF / Excel / CSV ফাইল আপলোড করুন",
    type=["pdf", "xlsx", "xls", "csv", "tsv"],
    accept_multiple_files=True,
    key="main_uploader",
)

if not uploaded_files:
    st.info("উপরের বক্স থেকে এক বা একাধিক শাখার Periodical Progress PDF, Excel বা CSV আপলোড করুন।")
    st.stop()

frames = []
status_rows = []
raw_pdf_texts = {}

for f in uploaded_files:
    raw = f.getvalue()
    if f.name.lower().endswith(".pdf"):
        meta, df_fo = parse_sdi_pdf(raw, f.name)
        raw_pdf_texts[f.name] = meta.get("raw_text", "")
    else:
        df_fo = parse_tabular_file(raw, f.name)

    row_count = 0 if df_fo is None or df_fo.empty else len(df_fo)
    status_rows.append({"File": f.name, "Parsed_Rows": row_count})
    if row_count > 0:
        frames.append(df_fo)

st.caption("আপলোড ও পার্সিং স্ট্যাটাস:")
st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)

if not frames:
    st.error("আপলোড করা ফাইল থেকে কোনো Field Officer রো পার্স করা যায়নি।")
    for fname, txt in raw_pdf_texts.items():
        with st.expander(f"PDF Text Preview: {fname}"):
            st.text(txt[:2500] or "PDF থেকে টেক্সট পাওয়া যায়নি।")
    st.stop()

df_all = enrich_metrics(pd.concat(frames, ignore_index=True))

with st.expander("🛠️ কলাম যাচাই (Total Due / OTR / PAR ভুল আসলে এখান থেকে দেখুন)"):
    st.write("ডিটেক্ট হওয়া কলাম:", list(df_all.columns))
    st.dataframe(
        df_all[["Branch", "FO_Code", "Field Officer Name", "Loan_Curr", "Total_Due_Curr", "OTR_Curr", "PAR_Curr"]].head(10),
        use_container_width=True,
    )

# Dropdown Filters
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

# 1. Summary Table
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
    {"Metric": "Member", "Prev": round(mem_prev, 2), "Curr": round(mem_curr, 2), "Diff": round(mem_curr - mem_prev, 2), "Status": "বৃদ্ধি" if mem_curr >= mem_prev else "হ্রাস"},
    {"Metric": "Savings", "Prev": round(sav_prev, 2), "Curr": round(sav_curr, 2), "Diff": round(sav_curr - sav_prev, 2), "Status": "বৃদ্ধি" if sav_curr >= sav_prev else "হ্রাস"},
    {"Metric": "Loan Outstanding", "Prev": round(loan_prev, 2), "Curr": round(loan_curr, 2), "Diff": round(loan_curr - loan_prev, 2), "Status": "বৃদ্ধি" if loan_curr >= loan_prev else "হ্রাস"},
    {"Metric": "Total Due Current", "Prev": np.nan, "Curr": round(due_curr, 2), "Diff": np.nan, "Status": "মনিটর করুন"},
    {"Metric": "OTR Curr (Avg %)", "Prev": 100.00, "Curr": round(otr_curr, 2) if pd.notna(otr_curr) else np.nan, "Diff": round(otr_curr - 100.0, 2) if pd.notna(otr_curr) else np.nan, "Status": "ঘাটতি (vs 100%)" if pd.notna(otr_curr) and otr_curr < 100 else "লক্ষ্য পূরণ"},
    {"Metric": "PAR Curr (Avg %)", "Prev": np.nan, "Curr": round(par_curr, 2) if pd.notna(par_curr) else np.nan, "Diff": round(par_curr, 2) if pd.notna(par_curr) else np.nan, "Status": "উচ্চ ঝুঁকি" if pd.notna(par_curr) and par_curr > 20 else "নিয়ন্ত্রণে"},
])

st.markdown("### ১. পূর্ববর্তী বনাম বর্তমান মাস")
st.dataframe(
    style_diff(summary_comp, ["Diff"]),
    use_container_width=True,
    column_config={
        "Prev": st.column_config.NumberColumn("Prev", format="%.2f"),
        "Curr": st.column_config.NumberColumn("Curr", format="%.2f"),
        "Diff": st.column_config.NumberColumn("Diff", format="%.2f"),
    },
)

# 2. Staff Breakdown Table
st.markdown("### ২. Field Officer Name অনুযায়ী বিস্তারিত তুলনা")
cols_show = [
    "Branch", "FO_Code", "Field Officer Name",
    "Member_Prev", "Member_Curr", "Member_Diff",
    "Savings_Prev", "Savings_Curr", "Savings_Diff", "Savings_Growth_%",
    "Loan_Prev", "Loan_Curr", "Loan_Diff",
    "Total_Due_Curr", "OTR_Curr", "PAR_Curr", "OTR_Gap_pp", "Action_Plan",
]
st.dataframe(
    style_diff(df_view[cols_show], ["Member_Diff", "Savings_Diff", "Savings_Growth_%", "Loan_Diff", "OTR_Gap_pp"]),
    use_container_width=True,
    column_config={
        "Savings_Prev": st.column_config.NumberColumn("Savings_Prev", format="%.2f"),
        "Savings_Curr": st.column_config.NumberColumn("Savings_Curr", format="%.2f"),
        "Savings_Diff": st.column_config.NumberColumn("Savings_Diff", format="%.2f"),
        "Savings_Growth_%": st.column_config.NumberColumn("Savings_Growth_%", format="%.2f"),
        "Loan_Prev": st.column_config.NumberColumn("Loan_Prev", format="%.2f"),
        "Loan_Curr": st.column_config.NumberColumn("Loan_Curr", format="%.2f"),
        "Loan_Diff": st.column_config.NumberColumn("Loan_Diff", format="%.2f"),
        "Total_Due_Curr": st.column_config.NumberColumn("Total Due Current", format="%.2f"),
        "OTR_Curr": st.column_config.NumberColumn("OTR Curr (%)", format="%.2f"),
        "PAR_Curr": st.column_config.NumberColumn("PAR Curr (%)", format="%.2f"),
        "OTR_Gap_pp": st.column_config.NumberColumn("OTR_Gap_pp", format="%.2f"),
    },
)

# 3. ML Risk & Stress Prediction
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
    pred_df["Stress_Index"] = reg_pipe.predict(ml_data).round(2)
    if y_clf.nunique() >= 2:
        clf_pipe = Pipeline([("scaler", StandardScaler()), ("model", clf)]).fit(ml_data, y_clf)
        pred_df["High_Risk_Prob_%"] = (clf_pipe.predict_proba(ml_data)[:, 1] * 100).round(2)

    if selected_staff_name != "সব স্টাফ (All Staff)":
        pred_df = pred_df[pred_df["Field Officer Name"] == selected_staff_name]

    st.dataframe(
        pred_df.sort_values("Stress_Index", ascending=False),
        use_container_width=True,
        column_config={
            "OTR_Curr": st.column_config.NumberColumn("OTR_Curr", format="%.2f"),
            "PAR_Curr": st.column_config.NumberColumn("PAR_Curr", format="%.2f"),
            "Stress_Index": st.column_config.NumberColumn("Stress_Index", format="%.2f"),
            "High_Risk_Prob_%": st.column_config.NumberColumn("High_Risk_Prob_%", format="%.2f"),
        },
    )
else:
    st.info("ML ঝুঁকি পূর্বাভাসের জন্য অন্তত ৪ জন স্টাফের সম্পূর্ণ ডেটা প্রয়োজন।")

# 4. Summary & LLM
st.markdown("### ৪. ঘাটতির করণীয় ও ভবিষ্যৎ পরিকল্পনা সামারি")
st.markdown(build_rule_based_summary(selected_branch, selected_staff_name, df_branch, df_view))

api_key = os.getenv("GEMINI_API_KEY", "")
if st.button("Gemini দিয়ে আরও বিস্তারিত সামারি তৈরি করুন"):
    if HAS_GENAI and api_key:
        client = genai.Client(api_key=api_key)
        target_instruction = (
            f"নির্দিষ্ট কর্মী '{selected_staff_name}'-এর নাম উল্লেখ করে তার ঘাটতির কারণ ও ভবিষ্যতে কীভাবে আরও ভালো করতে পারবেন তার পরামর্শ দিন।"
            if selected_staff_name != "সব স্টাফ (All Staff)"
            else f"নির্বাচিত শাখা '{selected_branch}'-এর সামগ্রিক ঘাটতি, সেরা ও দুর্বল স্টাফ, এবং পরবর্তী মাসের পরিকল্পনা দিন।"
        )
        prompt = (
            f"নির্বাচিত স্কোপ: {scope_title}\n"
            f"{target_instruction}\n"
            f"সামারি:\n{summary_comp.to_csv(index=False)}\n"
            f"বিস্তারিত:\n{df_view[cols_show].to_csv(index=False)}\n"
            "বাংলায় বুলেট পয়েন্টে লিখুন এবং সব সংখ্যা দশমিকের পর ২ ডিজিটে রাখুন।"
        )
        st.markdown(client.models.generate_content(model="gemini-2.5-flash", contents=prompt).text)
    else:
        st.info("GEMINI_API_KEY সেট করা না থাকায় উপরে স্বয়ংক্রিয় রুল-ভিত্তিক পরামর্শ দেখানো হয়েছে।")

# 5. Export
out_buf = io.BytesIO()
export_staff = df_view[cols_show].copy()
for c in export_staff.select_dtypes(include=[np.number]).columns:
    export_staff[c] = export_staff[c].round(2)

with pd.ExcelWriter(out_buf, engine="openpyxl") as writer:
    summary_comp.to_excel(writer, sheet_name="Summary_Comparison", index=False)
    export_staff.to_excel(writer, sheet_name="Staff_Comparison", index=False)

st.download_button(
    label="📥 তুলনামূলক রিপোর্ট (Excel) ডাউনলোড করুন",
    data=out_buf.getvalue(),
    file_name="sdi_mom_comparison.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
