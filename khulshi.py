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


def split_due_otr_par_from_line(line: str):
    """
    লাইনের শেষ থেকে Total Due Current, OTR Curr এবং PAR Curr আলাদা করে।
    উদাহরণ: ... 1,532,019.76 90.34 17.76
    """
    m = re.search(
        r"(?P<due>\d[\d,]*\.\d{2})\s+(?P<otr>\d{1,3}\.\d{2})\s+(?P<par>\d{1,3}\.\d{2})\s*$",
        line.strip(),
    )
    if not m:
        return np.nan, np.nan, np.nan, line
    total_due_curr = to_num(m.group("due"))
    otr_curr = float(m.group("otr"))
    par_curr = float(m.group("par"))
    prefix = line[: m.start()].strip()
    return total_due_curr, otr_curr, par_curr, prefix


def parse_sdi_pdf(file_bytes: bytes, file_name: str) -> tuple[dict, pd.DataFrame]:
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        text = "\n".join(p.extract_text() or "" for p in pdf.pages)

    m_branch = re.search(r"Branch Name & Code\s*:\s*(.+)", text)
    branch_name = m_branch.group(1).strip() if m_branch else file_name

    m_period = re.search(r"(\d{2}-\d{2}-\d{4}\s*(?:To|Το|to)\s*\d{2}-\d{2}-\d{4})", text)
    period = m_period.group(1).strip() if m_period else "Current Period"

    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines() if ln.strip()]
    fo_rows = []

    fo_pattern = re.compile(
        r"^(?:\d+\s+)?(\d{3,6})\s+(.+?)\s+(\d+)\s+(\d+)\s+(-?\d[\d,\.\s-]*)$"
    )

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

            total_due_curr, otr, par, _ = split_due_otr_par_from_line(ln)
            nums = [to_num(x) for x in re.findall(r"-?\d[\d,]*\.\d{2}|-?\d+", rest)]
            nums = [x for x in nums if not np.isnan(x)]

            if np.isnan(otr) and len(nums) >= 2:
                otr = nums[-2]
            if np.isnan(par) and len(nums) >= 1:
                par = nums[-1]
            if np.isnan(total_due_curr) and len(nums) >= 3:
                candidate_due = nums[-3]
                if abs(candidate_due) < 100_000_000:
                    total_due_curr = candidate_due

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
            # Fallback for PDF lines where member counts or spacing vary
            m_fb = re.match(r"^(?:\d+\s+)?(\d{3,6})\s+([A-Za-z][A-Za-z\s.\-']+?)\s+(-?\d[\d,\.\s-]*)$", ln)
            if m_fb:
                code, name, rest = m_fb.groups()
                nums = [to_num(x) for x in re.findall(r"-?\d[\d,]*\.\d{2}|-?\d+", rest)]
                nums = [x for x in nums if not np.isnan(x)]
                if len(nums) >= 4:
                    total_due_curr, otr, par, _ = split_due_otr_par_from_line(ln)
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

    df_fo = pd.DataFrame(fo_rows)
    return {"Branch": branch_name, "Period": period, "raw_text": text}, df_fo


def read_tabular_dataframe(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    name_lower = file_name.lower()
    head = file_bytes[:512].lstrip()

    if name_lower.endswith(".csv"):
        return pd.read_csv(io.BytesIO(file_bytes))
    if name_lower.endswith(".tsv"):
        return pd.read_csv(io.BytesIO(file_bytes), sep="\t")

    if file_bytes.startswith(b"PK"):
        try:
            xl = pd.ExcelFile(io.BytesIO(file_bytes), engine="openpyxl")
            return xl.parse(xl.sheet_names[0])
        except Exception as exc:
            st.error(f"`{file_name}` (.xlsx) পড়া যায়নি: {exc}")
            return pd.DataFrame()

    if file_bytes.startswith(b"\xd0\xcf\x11\xe0"):
        try:
            xl = pd.ExcelFile(io.BytesIO(file_bytes), engine="xlrd")
            return xl.parse(xl.sheet_names[0])
        except Exception as exc:
            st.warning(f"`{file_name}` পুরোনো .xls ফরম্যাটে আছে; fallback চেষ্টা করা হচ্ছে ({exc})।")

    if head.startswith((b"<html", b"<!doctype html", b"<table", b"<?xml", b"<ss:workbook", b"<workbook")):
        try:
            tables = pd.read_html(io.BytesIO(file_bytes))
            if tables:
                return tables[0]
        except Exception:
            pass
        try:
            return pd.read_xml(io.BytesIO(file_bytes))
        except Exception:
            pass

    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin1"):
        try:
            text_sample = file_bytes[:4096].decode(enc, errors="ignore")
            if "\t" in text_sample or "," in text_sample or ";" in text_sample:
                return pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python", encoding=enc)
        except Exception:
            continue

    with st.expander(f"🔍 `{file_name}` ফরম্যাট ডায়াগনস্টিক"):
        st.code(file_bytes[:300].decode("latin1", errors="replace"))

    st.error(
        f"`{file_name}` ফাইলটির ফরম্যাট শনাক্ত করা যায়নি। "
        "Excel/Calc-এ খুলে `.xlsx` বা `.csv` হিসেবে সেভ করে আবার আপলোড করুন।"
    )
    return pd.DataFrame()


def parse_tabular_file(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    df = read_tabular_dataframe(file_bytes, file_name)
    if df.empty:
        return pd.DataFrame()

    df.columns = [str(c).strip() for c in df.columns]
    col_branch = find_col(df, ["branch", "branchname"])
    col_code = find_col(df, ["fieldofficercode", "focode", "code"])
    col_name = find_col(df, ["fieldofficername", "fieldofficernam", "officername", "staffname", "name"])
    col_mem_prev = find_col(df, ["memberprev", "prevmember", "memberprevious"])
    col_mem_curr = find_col(df, ["membercurr", "currmember", "membercurrent", "member"])
    col_sav_prev = find_col(df, ["savingsprev", "prevsavings", "savingsprevious"])
    col_sav_curr = find_col(df, ["savingscurr", "currsavings", "savingscurrent", "savings"])
    col_loan_prev = find_col(df, ["loanprev", "prevloan", "loanprevious"])
    col_loan_curr = find_col(df, ["loancurr", "outstandingcurrent", "loanoutstanding", "loan"])
    col_due = find_col(df, ["totalduecurrent", "totaldue", "due"])
    col_otr = find_col(df, ["otrcurr", "otr"])
    col_par = find_col(df, ["parcurr", "par"])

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
    out["Staff_Label"] = np.where(
        out["FO_Code"].str.len() > 0,
        out["FO_Code"] + " - " + out["Field Officer Name"],
        out["Field Officer Name"],
    )
    return out


def enrich_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Member_Diff"] = df["Member_Curr"] - df["Member_Prev"]
    df["Savings_Diff"] = df["Savings_Curr"] - df["Savings_Prev"]
    df["Savings_Growth_%"] = np.where(
        df["Savings_Prev"] > 0,
        (df["Savings_Diff"] / df["Savings_Prev"]) * 100,
        np.nan,
    )
    df["Loan_Diff"] = df["Loan_Curr"] - df["Loan_Prev"]
    df["Loan_Growth_%"] = np.where(
        df["Loan_Prev"] > 0,
        (df["Loan_Diff"] / df["Loan_Prev"]) * 100,
        np.nan,
    )
    df["OTR_Gap_pp"] = df["OTR_Curr"] - 100.0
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
            f"- **বর্তমান চিত্র:** OTR **{otr_curr:.2f}%** (ঘাটতি **{otr_gap:.2f} pp**), PAR **{par_curr:.2f}%**, Total Due Current **{due_curr:,.2f}**।",
            f"- **পূর্ববর্তী বনাম বর্তমান:** সদস্য **{mem_diff:+.0f}**, সঞ্চয় **{sav_diff:+,.2f}**, ঋণস্থিতি **{loan_diff:+,.2f}**।",
        ]
        if otr_curr < 85:
            lines.append(f"- **OTR উন্নতির করণীয়:** {staff_title}-এর কিস্তি আদায় কম; কেন্দ্রভিত্তিক ২ দিন আগে রিমাইন্ডার দিন এবং শাখা ব্যবস্থাপকের সাথে যৌথ মাঠ ভিজিট করুন।")
        elif otr_curr < 92:
            lines.append(f"- **OTR উন্নতির করণীয়:** {staff_title}কে অন্তত **৯২%+** OTR-এ নিতে সাপ্তাহিক ওভারডিউ তালিকা আলাদা করে সকালের রুট প্ল্যানে রাখুন।")
        else:
            lines.append(f"- **OTR ধরে রাখার করণীয়:** {staff_title} ভালো অবস্থানে আছেন; এই ধারাবাহিকতা বজায় রেখে নতুন সদস্যের মান যাচাই করুন।")

        if par_curr > 25:
            lines.append(f"- **PAR কমানোর করণীয়:** {staff_title}-এর PAR ঝুঁকিপূর্ণ; ১৫ দিনের বিশেষ রিকভারি ড্রাইভ ও কেন্দ্র কমিটির মাধ্যমে ফলোআপ করুন।")
        elif par_curr > 15:
            lines.append(f"- **PAR কমানোর করণীয়:** {staff_title} যেন ২০%-এর নিচে নামতে পারেন সেজন্য নতুন ঋণ ছাড়ার আগে কিস্তি শৃঙ্খলা যাচাই করুন।")

        lines.append(
            f"- **ভবিষ্যৎ পরিকল্পনা:** {staff_title}-এর পরবর্তী মাসের লক্ষ্য হোক OTR **+{min(8.0, max(2.0, otr_gap * 0.5)):.1f} pp** বৃদ্ধি এবং PAR অন্তত **৩–৫ pp** কমানো।"
        )
        return "\n".join(lines)

    if selected_branch != "সব শাখা (All Branches)":
        branch_title = f"**{selected_branch}**"
        worst_fo = df_branch.sort_values(["OTR_Curr", "PAR_Curr"], ascending=[True, False]).iloc[0]
        best_fo = df_branch.sort_values(["OTR_Curr", "PAR_Curr"], ascending=[False, True]).iloc[0]
        return "\n".join([
            f"#### শাখাভিত্তিক পরামর্শ — {branch_title} (সব স্টাফ)",
            f"- **সার্বিক চিত্র:** গড় OTR **{otr_curr:.2f}%** (ঘাটতি **{otr_gap:.2f} pp**), গড় PAR **{par_curr:.2f}%**, মোট বকেয়া **{due_curr:,.2f}**।",
            f"- **সর্বোচ্চ নজরদারি প্রয়োজন:** **{worst_fo['Field Officer Name']}** (OTR {worst_fo['OTR_Curr']:.2f}%, PAR {worst_fo['PAR_Curr']:.2f}%)।",
            f"- **সেরা পারফরমার:** **{best_fo['Field Officer Name']}** (OTR {best_fo['OTR_Curr']:.2f}%, PAR {best_fo['PAR_Curr']:.2f}%)।",
            f"- **ভবিষ্যৎ পরিকল্পনা:** {branch_title}-এর পরবর্তী মাসে গড় OTR **>= 92%** লক্ষ্য রাখুন এবং সাপ্তাহিক বকেয়া রিভিউ করুন।",
        ])

    branch_rank = (
        df_branch.groupby("Branch", as_index=False)
        .agg(Avg_OTR=("OTR_Curr", "mean"), Avg_PAR=("PAR_Curr", "mean"), Total_Due=("Total_Due_Curr", "sum"))
        .sort_values(["Avg_OTR", "Avg_PAR"], ascending=[True, False])
    )
    weakest_branch = branch_rank.iloc[0]
    return "\n".join([
        "#### সামগ্রিক পরামর্শ — সব শাখা ও সব স্টাফ",
        f"- **সার্বিক চিত্র:** গড় OTR **{otr_curr:.2f}%** (ঘাটতি **{otr_gap:.2f} pp**), গড় PAR **{par_curr:.2f}%**, মোট বকেয়া **{due_curr:,.2f}**।",
        f"- **সবচেয়ে দুর্বল শাখা:** **{weakest_branch['Branch']}** (গড় OTR {weakest_branch['Avg_OTR']:.2f}%, গড় PAR {weakest_branch['Avg_PAR']:.2f}%)।",
        "- **আঞ্চলিক করণীয়:** PAR ২০%-এর বেশি থাকা শাখায় আলাদা রিকভারি টিম ও মাসিক FO কোচিং চালু করুন।",
    ])


# -----------------------------
# Upload Files
# -----------------------------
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
    if f.name.lower
