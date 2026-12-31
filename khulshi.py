import io
import json
import os
import re
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
from lxml import html as lh
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Khulshi Periodical Progress AI Dashboard", layout="wide")

DEFAULT_BRANCH = "Khulshi Branch"

NUMERIC_COLS = [
    "Member_Prev", "Member_Curr",
    "Borrower_Prev", "Borrower_Curr",
    "Savings_Prev", "Savings_Curr",
    "Loan_Prev", "Loan_Curr",
    "Due_Prev", "Due_Curr",
    "OTR_Prev", "OTR_Curr",
    "PAR_Prev", "PAR_Curr",
]

REQUIRED_COLS = ["FO_Code", "FO_Name"] + NUMERIC_COLS

DEMO_ROWS = [
    {
        "FO_Code": "2061", "FO_Name": "Md Asadul Islam",
        "Member_Prev": 15.00, "Member_Curr": 16.00,
        "Borrower_Prev": 9.00, "Borrower_Curr": 10.00,
        "Savings_Prev": 156015.00, "Savings_Curr": 177343.00,
        "Loan_Prev": 830225.71, "Loan_Curr": 888858.80,
        "Due_Prev": 0.00, "Due_Curr": 0.00,
        "OTR_Prev": 100.00, "OTR_Curr": 100.00,
        "PAR_Prev": 0.00, "PAR_Curr": 0.00,
    },
    {
        "FO_Code": "2171", "FO_Name": "MD ABDUL KADER",
        "Member_Prev": 147.00, "Member_Curr": 140.00,
        "Borrower_Prev": 92.00, "Borrower_Curr": 86.00,
        "Savings_Prev": 1411799.00, "Savings_Curr": 1286220.00,
        "Loan_Prev": 6146190.84, "Loan_Curr": 5836496.13,
        "Due_Prev": 191421.70, "Due_Curr": 324128.52,
        "OTR_Prev": 100.00, "OTR_Curr": 82.18,
        "PAR_Prev": 0.00, "PAR_Curr": 17.16,
    },
    {
        "FO_Code": "2926", "FO_Name": "MD JUEL RANA",
        "Member_Prev": 266.00, "Member_Curr": 266.00,
        "Borrower_Prev": 167.00, "Borrower_Curr": 170.00,
        "Savings_Prev": 4315236.00, "Savings_Curr": 4510651.00,
        "Loan_Prev": 768425.04, "Loan_Curr": 1034975.58,
        "Due_Prev": 768425.04, "Due_Curr": 1034975.58,
        "OTR_Prev": 100.00, "OTR_Curr": 88.28,
        "PAR_Prev": 0.00, "PAR_Curr": 13.97,
    },
]


def make_empty_df(rows: int = 3) -> pd.DataFrame:
    data = []
    for _ in range(rows):
        row = {"FO_Code": "", "FO_Name": ""}
        for col in NUMERIC_COLS:
            row[col] = np.nan
        data.append(row)
    return enforce_dtypes(pd.DataFrame(data, columns=REQUIRED_COLS))


def enforce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return make_empty_df(3)
    d = df.copy()
    for col in REQUIRED_COLS:
        if col not in d.columns:
            d[col] = "" if col in ("FO_Code", "FO_Name") else np.nan
    d = d[REQUIRED_COLS].reset_index(drop=True)
    d["FO_Code"] = d["FO_Code"].fillna("").astype(str)
    d["FO_Name"] = d["FO_Name"].fillna("").astype(str)
    for col in NUMERIC_COLS:
        d[col] = pd.to_numeric(d[col], errors="coerce").astype("float64")
    return d


def clean_num(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip()
    if s == "":
        return np.nan
    s = re.sub(r"[^\d.\-]", "", s)
    try:
        return round(float(s), 2) if s not in ("", "-", ".", "-.") else np.nan
    except ValueError:
        return np.nan


def is_html_content(raw: bytes) -> bool:
    sample = raw[:4096].lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    return any(tok in sample for tok in (b"<html", b"<!doctype", b"<table", b"<div", b"<tr"))


def cells_to_record(cells: list[str]) -> dict | None:
    cells = [re.sub(r"\s+", " ", str(c or "")).strip() for c in cells]
    if len(cells) < 10 or not re.fullmatch(r"\d+", cells[0]):
        return None
    if len(cells) >= 28:
        due_prev = clean_num(cells[22]) if len(cells) > 22 else 0.00
        due_curr = clean_num(cells[26]) if len(cells) > 26 else 0.00
        return {
            "FO_Code": cells[1],
            "FO_Name": cells[2],
            "Member_Prev": clean_num(cells[3]),
            "Member_Curr": clean_num(cells[4]),
            "Savings_Prev": clean_num(cells[7]),
            "Savings_Curr": clean_num(cells[8]),
            "Loan_Prev": clean_num(cells[9]),
            "Loan_Curr": clean_num(cells[10]),
            "Borrower_Prev": clean_num(cells[14]),
            "Borrower_Curr": clean_num(cells[15]),
            "Due_Prev": due_prev,
            "Due_Curr": due_curr,
            "OTR_Prev": 100.00,
            "OTR_Curr": clean_num(cells[27]),
            "PAR_Prev": 0.00,
            "PAR_Curr": clean_num(cells[28]) if len(cells) > 28 else 0.00,
        }
    return None


def parse_html_xls(raw: bytes) -> tuple[pd.DataFrame, dict]:
    text = raw.decode("utf-8", errors="replace")
    doc = lh.fromstring(text)
    full_text = re.sub(r"\s+", " ", " ".join(doc.xpath("//text()"))).strip()

    meta = {"format": "HTML-XLS", "branch": None, "reporting_date": None, "print_date": None}
    m_br = re.search(
        r"Branch Name\s*&\s*Code\s*:?\s*(.+?)(?=\s+Branch Address|\s+Reporting Date|$)",
        full_text,
        re.I,
    )
    if m_br:
        meta["branch"] = m_br.group(1).strip()
    m_rep = re.search(r"Reporting Date\s*:?\s*([0-9\-]+\s+To\s+[0-9\-]+)", full_text, re.I)
    if m_rep:
        meta["reporting_date"] = m_rep.group(1).strip()
    m_pr = re.search(r"Print Date\s*:?\s*([0-9\-]+)", full_text, re.I)
    if m_pr:
        meta["print_date"] = m_pr.group(1).strip()

    records = []
    for tr in doc.xpath("//table//tr"):
        cells = [re.sub(r"\s+", " ", td.text_content()).strip() for td in tr.xpath("./th|./td")]
        rec = cells_to_record(cells)
        if rec:
            records.append(rec)
    return pd.DataFrame(records), meta


def map_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {str(c).strip().lower(): c for c in df.columns if c is not None}

    def pick(candidates, default=np.nan, is_str=False):
        for cand in candidates:
            if cand.lower() in col_map:
                return df[col_map[cand.lower()]]
        return pd.Series(["" if is_str else default] * len(df))

    return pd.DataFrame({
        "FO_Code": pick(["fo_code", "field officer code", "code"], "", True).astype(str),
        "FO_Name": pick(["fo_name", "field officer name", "staff", "name"], "", True).astype(str),
        "Member_Prev": pick(["member_prev", "member prev", "prev member"]).map(clean_num),
        "Member_Curr": pick(["member_curr", "member curr", "member balance"]).map(clean_num),
        "Borrower_Prev": pick(["borrower_prev", "borrower prev", "prev borrower"]).map(clean_num),
        "Borrower_Curr": pick(["borrower_curr", "borrower curr", "borrower no"]).map(clean_num),
        "Savings_Prev": pick(["savings_prev", "savings prev", "savings balance"]).map(clean_num),
        "Savings_Curr": pick(["savings_curr", "savings curr"]).map(clean_num),
        "Loan_Prev": pick(["loan_prev", "loan prev", "loan outstanding"]).map(clean_num),
        "Loan_Curr": pick(["loan_curr", "loan curr"]).map(clean_num),
        "Due_Prev": pick(["due_prev", "total due previous", "বকেয়া পূর্ব"]).map(clean_num),
        "Due_Curr": pick(["due_curr", "total due current", "বকেয়া বর্তমান"]).map(clean_num),
        "OTR_Prev": pick(["otr_prev", "prev otr"], 100.00).map(clean_num),
        "OTR_Curr": pick(["otr_curr", "otr", "curr otr"]).map(clean_num),
        "PAR_Prev": pick(["par_prev", "prev par"], 0.00).map(clean_num),
        "PAR_Curr": pick(["par_curr", "par", "curr par"]).map(clean_num),
    })


def extract_positional_from_raw_sheet(raw_df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, row in raw_df.iterrows():
        cells = ["" if pd.isna(v) else str(v).strip() for v in row.tolist()]
        rec = cells_to_record(cells)
        if rec:
            records.append(rec)
    return pd.DataFrame(records)


def parse_uploaded_file(uploaded_file) -> tuple[pd.DataFrame, dict]:
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    meta = {
        "file_name": uploaded_file.name,
        "size_kb": round(len(raw) / 1024, 2),
        "format": name.split(".")[-1].upper() if "." in name else "FILE",
    }

    if name.endswith((".html", ".htm")) or (name.endswith(".xls") and is_html_content(raw)):
        df, h_meta = parse_html_xls(raw)
        meta.update(h_meta)
        if not df.empty:
            return df, meta
        raise ValueError("HTML/XLS ফাইলে ফিল্ড অফিসারের সারি পাওয়া যায়নি।")

    if name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw))
        meta["sheets"] = ["CSV"]
        mapped = map_dataframe_columns(df)
        has_named = any(
            k in [str(c).strip().lower() for c in df.columns]
            for k in ("fo_name", "field officer name", "member_curr", "savings_curr", "loan_curr", "due_curr")
        )
        if has_named and not mapped.empty:
            return mapped, meta
        raise ValueError("CSV ফাইলে মাইক্রোক্রেডিট কলাম মেলেনি (প্রিভিউ মোডে দেখানো হবে)।")

    if name.endswith((".xlsx", ".xls")):
        engine = "openpyxl" if name.endswith(".xlsx") else "xlrd"
        xls = pd.ExcelFile(io.BytesIO(raw), engine=engine)
        meta["sheets"] = xls.sheet_names
        for sheet in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet)
            mapped = map_dataframe_columns(df)
            has_named = any(
                k in [str(c).strip().lower() for c in df.columns]
                for k in ("fo_name", "field officer name", "member_curr", "savings_curr", "loan_curr", "due_curr")
            )
            if has_named and not mapped.empty:
                meta["active_sheet"] = sheet
                return mapped, meta

            raw_sheet = pd.read_excel(xls, sheet_name=sheet, header=None)
            pos_df = extract_positional_from_raw_sheet(raw_sheet)
            if not pos_df.empty:
                meta["active_sheet"] = sheet
                return pos_df, meta

        raise ValueError("Excel শিটে মাইক্রোক্রেডিট কলাম মেলেনি (প্রিভিউ মোডে দেখানো হবে)।")

    if name.endswith(".pdf"):
        import pdfplumber
        records = []
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            meta["pages"] = len(pdf.pages)
            for page in pdf.pages:
                for tbl in page.extract_tables() or []:
                    for row in tbl:
                        rec = cells_to_record(row or [])
                        if rec:
                            records.append(rec)
        if records:
            return pd.DataFrame(records), meta
        raise ValueError("PDF টেবিল থেকে ফিল্ড অফিসারের সারি পড়া যায়নি (প্রিভিউ মোডে দেখানো হবে)।")

    raise ValueError("মাইক্রোক্রেডিট স্কিমায় পড়ার মতো ফাইল নয় (প্রিভিউ মোডে দেখানো হবে)।")


def render_universal_preview(uploaded_file):
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()

    st.subheader("০.১ ফাইলের মূল কন্টেন্ট প্রিভিউ (Universal Viewer)")
    if name.endswith((".png", ".jpg", ".jpeg", ".webp")):
        st.image(raw, caption=uploaded_file.name, use_container_width=True)
    elif name.endswith((".txt", ".md", ".log", ".json", ".html", ".htm")):
        text = raw.decode("utf-8", errors="replace")
        st.text_area("ফাইলের কন্টেন্ট", value=text[:20000], height=300)
    elif name.endswith(".csv"):
        try:
            df_raw = pd.read_csv(io.BytesIO(raw))
            st.dataframe(df_raw.head(50), use_container_width=True, hide_index=True)
        except Exception:
            st.text_area("CSV কন্টেন্ট", value=raw.decode("utf-8", errors="replace")[:20000], height=260)
    elif name.endswith((".xlsx", ".xls")):
        try:
            engine = "openpyxl" if name.endswith(".xlsx") else "xlrd"
            xls = pd.ExcelFile(io.BytesIO(raw), engine=engine)
            sheet = st.selectbox("শিট নির্বাচন করুন", xls.sheet_names, key="preview_sheet_sel")
            df_raw = pd.read_excel(xls, sheet_name=sheet)
            st.dataframe(df_raw.head(50), use_container_width=True, hide_index=True)
        except Exception as e:
            st.info(f"Excel প্রিভিউ দেখানো যায়নি: {e}")
    elif name.endswith(".pdf"):
        try:
            import pdfplumber
            with pdfplumber.open(io.BytesIO(raw)) as pdf:
                pages_text = "\n\n".join(
                    f"--- Page {i + 1} ---\n{(p.extract_text() or '').strip()}"
                    for i, p in enumerate(pdf.pages[:5])
                )
            st.text_area("PDF টেক্সট প্রিভিউ (প্রথম ৫ পৃষ্ঠা)", value=pages_text[:20000], height=300)
        except Exception as e:
            st.info(f"PDF প্রিভিউ দেখানো যায়নি: {e}")
    else:
        st.info("এই ফাইল ফরম্যাটের সরাসরি প্রিভিউ নেই; মেটাডেটা ও ডাউনলোড সংরক্ষিত আছে।")


def apply_editor_delta(base_df: pd.DataFrame, editor_state: dict | None) -> pd.DataFrame:
    d = enforce_dtypes(base_df)
    if not isinstance(editor_state, dict):
        return d

    edited_rows = editor_state.get("edited_rows") or {}
    for row_idx, changes in edited_rows.items():
        idx = int(row_idx)
        if idx in d.index and isinstance(changes, dict):
            for col, val in changes.items():
                if col in NUMERIC_COLS:
                    d.loc[idx, col] = clean_num(val)
                elif col in REQUIRED_COLS:
                    d.loc[idx, col] = "" if val is None else str(val)

    added_rows = editor_state.get("added_rows") or []
    if added_rows:
        new_recs = []
        for row in added_rows:
            rec = {c: ("" if c in ("FO_Code", "FO_Name") else np.nan) for c in REQUIRED_COLS}
            if isinstance(row, dict):
                for col, val in row.items():
                    if col in NUMERIC_COLS:
                        rec[col] = clean_num(val)
                    elif col in REQUIRED_COLS:
                        rec[col] = "" if val is None else str(val)
            new_recs.append(rec)
        d = pd.concat([d, pd.DataFrame(new_recs, columns=REQUIRED_COLS)], ignore_index=True)

    deleted_rows = editor_state.get("deleted_rows") or []
    if deleted_rows:
        drop_idx = [int(i) for i in deleted_rows if int(i) in d.index]
        if drop_idx:
            d = d.drop(index=drop_idx).reset_index(drop=True)

    return enforce_dtypes(d)


def append_audit_log(action: str, detail: str = ""):
    st.session_state.edit_audit_log.append({
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Branch": st.session_state.active_branch,
        "Action": action,
        "Detail": detail,
    })


def validate_inputs(df: pd.DataFrame) -> list[str]:
    warnings = []
    codes = [c.strip() for c in df["FO_Code"].astype(str) if c.strip()]
    dups = sorted({c for c in codes if codes.count(c) > 1})
    if dups:
        warnings.append(f"⚠️ ডুপ্লিকেট FO Code পাওয়া গেছে: {', '.join(dups)}")

    for col in ("OTR_Prev", "OTR_Curr", "PAR_Prev", "PAR_Curr"):
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        bad = vals[(vals < 0) | (vals > 100)]
        if not bad.empty:
            warnings.append(f"⚠️ `{col}` কলামে ০–১০০ সীমার বাইরের মান আছে।")
    return warnings


def compute_comparison(df: pd.DataFrame) -> pd.DataFrame:
    d = enforce_dtypes(df)
    for col in NUMERIC_COLS:
        d[col] = d[col].fillna(0.00).round(2)
    for metric in ["Member", "Borrower", "Savings", "Loan", "Due"]:
        prev = d[f"{metric}_Prev"]
        curr = d[f"{metric}_Curr"]
        d[f"{metric}_Diff"] = (curr - prev).round(2)
        d[f"{metric}_Ach_%"] = np.round(np.where(prev != 0, (curr / prev) * 100.0, np.nan), 2)
    d["OTR_Diff"] = (d["OTR_Curr"] - d["OTR_Prev"]).round(2)
    d["PAR_Diff"] = (d["PAR_Curr"] - d["PAR_Prev"]).round(2)
    return d


def has_meaningful_data(comp: pd.DataFrame) -> bool:
    return float(comp[NUMERIC_COLS].to_numpy().sum()) != 0.0


def run_ml_suite(comp: pd.DataFrame) -> pd.DataFrame:
    res = comp[["FO_Code", "FO_Name", "OTR_Curr", "PAR_Curr", "Due_Curr", "Loan_Diff", "Savings_Diff"]].copy()
    n = len(res)

    inactive_mask = (
        (comp["PAR_Curr"] == 0.0)
        & (comp["Due_Curr"] == 0.0)
        & (comp["Loan_Curr"] == 0.0)
        & (comp["Savings_Curr"] == 0.0)
    )
    par_risk = np.clip(comp["PAR_Curr"] * 2.5, 0, 45)
    otr_risk = np.where(comp["OTR_Curr"] > 0, np.clip((100.0 - comp["OTR_Curr"]) * 1.5, 0, 30), 0.0)
    due_risk = np.where(comp["Due_Diff"] > 0, 15.0, 0.0)
    drop_risk = np.where((comp["Member_Diff"] < 0) & (comp["Borrower_Diff"] < 0), 10.0, 0.0)
    raw_risk = np.clip(par_risk + otr_risk + due_risk + drop_risk, 0, 100)
    res["Risk_Score_0_100"] = np.where(inactive_mask, 0.0, raw_risk).round(2)

    res["Dropout_Alert"] = np.where(
        (comp["Member_Diff"] < 0) & (comp["Borrower_Diff"] < 0),
        "সদস্য ও ঋণী উভয়ই কমেছে",
        np.where(comp["Member_Diff"] < 0, "সদস্য কমেছে", "স্বাভাবিক"),
    )

    if n >= 2 and has_meaningful_data(comp):
        feats = res[["OTR_Curr", "PAR_Curr", "Due_Curr", "Loan_Diff", "Savings_Diff"]].values
        X_scaled = StandardScaler().fit_transform(feats)

        iso = IsolationForest(contamination="auto", random_state=42)
        iso_flag = iso.fit_predict(X_scaled)

        lof = LocalOutlierFactor(n_neighbors=min(n - 1, 5))
        lof_flag = lof.fit_predict(X_scaled)

        risk_votes = (iso_flag == -1).astype(int) + (lof_flag == -1).astype(int)
        res["Anomaly_Status"] = np.where(risk_votes >= 1, "ঝুঁকিপূর্ণ/ব্যতিক্রম", "স্বাভাবিক")

        km = KMeans(n_clusters=min(3, n), n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        res["Cluster_Group"] = [f"Group-{i + 1}" for i in labels]

        model = Ridge(alpha=1.0)
        y_target = np.clip(res["OTR_Curr"].values - 0.15 * res["PAR_Curr"].values + 3.0, 0, 100)
        model.fit(X_scaled, y_target)
        res["Projected_Next_OTR"] = np.clip(model.predict(X_scaled), 0, 100).round(2)
    else:
        res["Anomaly_Status"] = "ডেটা নেই"
        res["Cluster_Group"] = "-"
        res["Projected_Next_OTR"] = 0.00
    return res


def run_consistency_audit(comp: pd.DataFrame) -> list[str]:
    if not has_meaningful_data(comp):
        return ["কোনো ডেটা নেই; অডিট চালানোর জন্য ফাইল আপলোড করুন বা ম্যানুয়ালি মান বসান।"]

    findings = []
    for _, r in comp.iterrows():
        label = r["FO_Name"] or r["FO_Code"] or "অজ্ঞাত FO"
        if r["Loan_Diff"] > 0 and r["Savings_Diff"] < 0:
            findings.append(f"⚠️ **{label}**: ঋণস্থিতি বেড়েছে (`{r['Loan_Diff']:+.2f}`), কিন্তু সঞ্চয় কমেছে (`{r['Savings_Diff']:+.2f}`)।")
        if r["OTR_Curr"] >= 95 and r["Due_Diff"] > 0:
            findings.append(f"⚠️ **{label}**: OTR উচ্চ (`{r['OTR_Curr']:.2f}%`), তবুও বকেয়া বেড়েছে (`{r['Due_Diff']:+.2f}`) — এক্সপায়ার্ড/ওভারডিউ হিসাব যাচাই করুন।")
        if r["PAR_Curr"] > 25:
            findings.append(f"🚨 **{label}**: PAR অত্যন্ত বেশি (`{r['PAR_Curr']:.2f}%`) — জরুরি ফিল্ড ভিজিট প্রয়োজন।")
    return findings or ["✅ কোনো বড় অসঙ্গতি ধরা পড়েনি।"]


def build_whatsapp_summary(branch_name: str, comp: pd.DataFrame, ml_df: pd.DataFrame) -> str:
    if not has_meaningful_data(comp):
        return f"*{branch_name}*\nকোনো ডেটা যুক্ত করা হয়নি।"

    m_prev, m_curr = comp["Member_Prev"].sum(), comp["Member_Curr"].sum()
    b_prev, b_curr = comp["Borrower_Prev"].sum(), comp["Borrower_Curr"].sum()
    s_prev, s_curr = comp["Savings_Prev"].sum(), comp["Savings_Curr"].sum()
    l_prev, l_curr = comp["Loan_Prev"].sum(), comp["Loan_Curr"].sum()
    d_prev, d_curr = comp["Due_Prev"].sum(), comp["Due_Curr"].sum()
    avg_otr = comp["OTR_Curr"].mean()
    avg_par = comp["PAR_Curr"].mean()
    top_risk = ml_df.sort_values("Risk_Score_0_100", ascending=False).head(2)

    risk_lines = [
        f"• {row['FO_Name'] or row['FO_Code']}: Risk {row['Risk_Score_0_100']:.2f}/100 ({row['Anomaly_Status']})"
        for _, row in top_risk.iterrows()
    ]
    return (
        f"📊 *{branch_name} — Periodical Progress*\n"
        f"• সদস্য: {m_curr:.0f} ({m_curr - m_prev:+.0f})\n"
        f"• ঋণী: {b_curr:.0f} ({b_curr - b_prev:+.0f})\n"
        f"• সঞ্চয়: {s_curr:,.2f} ({s_curr - s_prev:+,.2f})\n"
        f"• ঋণস্থিতি: {l_curr:,.2f} ({l_curr - l_prev:+,.2f})\n"
        f"• বকেয়া: {d_curr:,.2f} ({d_curr - d_prev:+,.2f})\n"
        f"• গড় OTR: {avg_otr:.2f}% | গড় PAR: {avg_par:.2f}%\n"
        f"🎯 *ফোকাস FO:*\n" + "\n".join(risk_lines)
    )


def answer_sheet_question(question: str, comp: pd.DataFrame, ml_df: pd.DataFrame) -> str:
    q = question.strip().lower()
    if not q:
        return "একটি প্রশ্ন লিখুন।"
    if not has_meaningful_data(comp):
        return "ড্যাশবোর্ডে এখনো কোনো ডেটা নেই।"

    merged = pd.concat(
        [comp.reset_index(drop=True), ml_df[["Risk_Score_0_100", "Projected_Next_OTR"]].reset_index(drop=True)],
        axis=1,
    )
    if any(k in q for k in ("বকেয়া", "due")):
        row = merged.sort_values("Due_Diff", ascending=False).iloc[0]
        return f"বকেয়ার পরিবর্তন সবচেয়ে বেশি **{row['FO_Name'] or row['FO_Code']}**-এর (`{row['Due_Diff']:+.2f}`, বর্তমান `{row['Due_Curr']:.2f}`)।"
    if any(k in q for k in ("ঝুঁকি", "risk", "ভিজিট", "par")):
        row = merged.sort_values("Risk_Score_0_100", ascending=False).iloc[0]
        return f"সবচেয়ে বেশি ঝুঁকিতে আছেন **{row['FO_Name'] or row['FO_Code']}** (Risk Score: `{row['Risk_Score_0_100']:.2f}/100`, PAR: `{row['PAR_Curr']:.2f}%`)।"
    if any(k in q for k in ("সঞ্চয়", "savings")):
        row = merged.sort_values("Savings_Diff", ascending=False).iloc[0]
        return f"সঞ্চয়ে সবচেয়ে বেশি প্রবৃদ্ধি **{row['FO_Name'] or row['FO_Code']}**-এর (`{row['Savings_Diff']:+.2f}`)।"
    if any(k in q for k in ("otr", "পরের মাস", "প্রক্ষেপণ")):
        row = merged.sort_values("Projected_Next_OTR", ascending=True).iloc[0]
        return f"প্রক্ষেপিত পরবর্তী OTR সবচেয়ে কম **{row['FO_Name'] or row['FO_Code']}**-এর (`{row['Projected_Next_OTR']:.2f}%`)।"
    return f"মোট সদস্য `{comp['Member_Curr'].sum():.0f}`, মোট বকেয়া `{comp['Due_Curr'].sum():.2f}`, গড় OTR `{comp['OTR_Curr'].mean():.2f}%`।"


def generate_llm_advice(branch_name: str, comp: pd.DataFrame, ml_df: pd.DataFrame) -> str:
    if not has_meaningful_data(comp):
        return "কোনো ফাইল আপলোড করা হয়নি বা সব সেল ফাঁকা আছে। ডেটা আপলোড করুন অথবা ম্যানুয়ালি টাইপ করুন।"

    merged = pd.concat(
        [
            comp.reset_index(drop=True),
            ml_df[["Risk_Score_0_100", "Anomaly_Status", "Cluster_Group", "Projected_Next_OTR"]].reset_index(drop=True),
        ],
        axis=1,
    )

    top_par = merged.sort_values("PAR_Curr", ascending=False).iloc[0]
    top_due = merged.sort_values("Due_Diff", ascending=False).iloc[0]
    total_due_diff = merged["Due_Diff"].sum()
    avg_par = merged["PAR_Curr"].mean()

    header_lines = [
        f"**মিটিং ব্রিফ — {branch_name}:** গড় PAR `{avg_par:.2f}%`, মোট বকেয়া পরিবর্তন `{total_due_diff:+,.2f}`। "
        f"প্রথম ফোকাস: **{top_par['FO_Name'] or top_par['FO_Code']}** (PAR `{top_par['PAR_Curr']:.2f}%`), "
        f"বকেয়া বৃদ্ধিতে শীর্ষে **{top_due['FO_Name'] or top_due['FO_Code']}** (`{top_due['Due_Diff']:+,.2f}`)।",
        "",
    ]

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            summary_rows = "\n".join(
                f"- {r['FO_Name']} ({r['FO_Code']}): Risk {r['Risk_Score_0_100']:.2f}, PAR {r['PAR_Curr']:.2f}%, "
                f"DueCurr {r['Due_Curr']:.2f}, DueDiff {r['Due_Diff']:+.2f}, MemDiff {r['Member_Diff']:+.0f}, "
                f"BorDiff {r['Borrower_Diff']:+.0f}, SavDiff {r['Savings_Diff']:+.2f}, LoanDiff {r['Loan_Diff']:+.2f}, "
                f"OTR {r['OTR_Curr']:.2f} (Proj {r['Projected_Next_OTR']:.2f}), Cluster {r['Cluster_Group']}"
                for _, r in merged.iterrows()
            )
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "আপনি একজন অভিজ্ঞ মাইক্রোক্রেডিট রিজিওনাল ম্যানেজার অ্যাসিস্ট্যান্ট। "
                            "প্রতিটি FO-এর জন্য আগের মতো একঘেয়ে বাক্য না লিখে তার PAR, বকেয়া বৃদ্ধি, সদস্য/ঋণী পরিবর্তন, "
                            "সঞ্চয়-ঋণ ভারসাম্য ও ক্লাস্টার অনুযায়ী আলাদা, সুনির্দিষ্ট বাংলা পরামর্শ দিন। "
                            "যাদের PAR 0 এবং বকেয়া 0, তাদের অকারণে ওভারডিউ ভিজিটের পরামর্শ দেবেন না।"
                        ),
                    },
                    {"role": "user", "content": f"ব্রাঞ্চ: {branch_name}\n{summary_rows}"},
                ],
                temperature=0.4,
            )
            return "\n".join(header_lines) + resp.choices[0].message.content
        except Exception as e:
            header_lines.append(f"*(LLM কল ব্যর্থ: {e} — ডায়নামিক রুল + ML পরামর্শ দেখানো হলো)*\n")
    else:
        header_lines.append("*(OPENAI_API_KEY সেট নেই — ডায়নামিক রুল + ML পরামর্শ দেখানো হলো)*\n")

    merged_sorted = merged.sort_values(["Risk_Score_0_100", "Due_Curr"], ascending=[False, False])
    advice_lines = []

    for _, r in merged_sorted.iterrows():
        name = r["FO_Name"] or r["FO_Code"] or "অজ্ঞাত FO"
        par = float(r["PAR_Curr"])
        due_curr = float(r["Due_Curr"])
        due_diff = float(r["Due_Diff"])
        mem_diff = float(r["Member_Diff"])
        bor_diff = float(r["Borrower_Diff"])
        sav_diff = float(r["Savings_Diff"])
        loan_diff = float(r["Loan_Diff"])
        otr_curr = float(r["OTR_Curr"])
        proj_otr = float(r["Projected_Next_OTR"])
        risk = float(r["Risk_Score_0_100"])
        anomaly = r["Anomaly_Status"]
        cluster = r["Cluster_Group"]

        if par == 0.0 and due_curr == 0.0 and loan_diff == 0.0 and sav_diff == 0.0:
            if mem_diff < 0 or bor_diff < 0:
                advice_lines.append(
                    f"* **{name}** (Risk `{risk:.2f}`, {cluster}): বকেয়া/PAR নেই, তবে সদস্য/ঋণী কমেছে (`{mem_diff:+.0f}`/`{bor_diff:+.0f}`) — "
                    f"পোর্টফোলিও হ্রাসের কারণ ও ফাইল স্থানান্তর যাচাই করুন।"
                )
            else:
                advice_lines.append(
                    f"* **{name}** (Risk `{risk:.2f}`, {cluster}): সক্রিয় বকেয়া বা PAR নেই — "
                    f"নতুন সদস্য/ঋণ বিস্তারের সুযোগ ও ফাইল অ্যাক্টিভেশন স্ট্যাটাস পর্যালোচনা করুন।"
                )
            continue

        actions = []
        if par >= 30.0 or risk >= 85.0:
            actions.append("BM-সহ জরুরি জয়েন্ট ফিল্ড ভিজিট ও কেস-ভিত্তিক রিকাভারি প্ল্যান")
        elif par >= 15.0:
            actions.append("মেয়াদোত্তীর্ণ লোন বয়সভিত্তিক ভাগ করে সাপ্তাহিক আদায় লক্ষ্য নির্ধারণ")

        if due_diff >= 2_000_000:
            actions.append(f"বকেয়া লাফিয়ে বেড়েছে (`{due_diff:+,.2f}`) — বড় অঙ্কের কিস্তি/সেটেলমেন্ট ফলো-আপ")
        elif due_diff > 0:
            actions.append(f"বকেয়া বৃদ্ধি (`{due_diff:+,.2f}`) ঠেকাতে কিস্তির দিনেই প্রাক-রিমাইন্ডার")

        if mem_diff < 0 and bor_diff < 0:
            actions.append("সদস্য ও ঋণী উভয়ই কমেছে — গ্রুপ মিটিং ও ড্রপআউট কারণ নথিভুক্তি")
        elif loan_diff > 0 and sav_diff < 0:
            actions.append("ঋণ বাড়লেও সঞ্চয় কমেছে — সঞ্চয় জমার শৃঙ্খলা ও লোন-টু-সেভিংস অনুপাত যাচাই")

        if anomaly != "স্বাভাবিক" and not actions:
            actions.append(f"ML আউটলায়ার ({cluster}) — ডিসবার্সমেন্ট ও কালেকশন এন্ট্রিতে ক্রস-চেক")

        if proj_otr < otr_curr - 5 and otr_curr > 0:
            actions.append(f"পরবর্তী OTR `{proj_otr:.2f}%`-এ নামার ইঙ্গিত — ওভারডিউ ক্লিয়ারেন্সে জোর")

        if not actions:
            actions.append(f"OTR `{otr_curr:.2f}%` মোটামুটি ঠিক আছে — বিদ্যমান আদায় গতি ধরে রাখুন")

        action_text = " + ".join(actions[:2])
        advice_lines.append(
            f"* **{name}** (Risk `{risk:.2f}`, {cluster}): PAR `{par:.2f}%`, বকেয়া `{due_diff:+,.2f}` — {action_text}।"
        )

    return "\n".join(header_lines + advice_lines)


def build_excel_export(
    branch_name: str,
    working_df: pd.DataFrame,
    comp: pd.DataFrame,
    due_df: pd.DataFrame,
    ml_df: pd.DataFrame,
    audit_df: pd.DataFrame,
) -> bytes | None:
    try:
        from openpyxl.styles import PatternFill
    except ImportError:
        return None

    buf = io.BytesIO()
    green_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    red_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        working_df.to_excel(writer, sheet_name="Input", index=False)
        comp.to_excel(writer, sheet_name="Comparison", index=False)
        due_df.to_excel(writer, sheet_name="Due_Analysis", index=False)
        ml_df.to_excel(writer, sheet_name="ML_Suite", index=False)
        audit_df.to_excel(writer, sheet_name="Audit_Log", index=False)

        ws = writer.sheets["Comparison"]
        headers = [cell.value for cell in ws[1]]
        pos_cols = {"Member_Diff", "Borrower_Diff", "Savings_Diff", "Loan_Diff", "OTR_Diff"}
        neg_cols = {"PAR_Diff"}
        for col_idx, h in enumerate(headers, start=1):
            if h in pos_cols or h in neg_cols:
                for row_idx in range(2, ws.max_row + 1):
                    cell = ws.cell(row=row_idx, column=col_idx)
                    if isinstance(cell.value, (int, float)) and not np.isnan(cell.value):
                        if h in pos_cols:
                            cell.fill = (
                                green_fill
                                if cell.value > 0
                                else (red_fill if cell.value < 0 else PatternFill(fill_type=None))
                            )
                        else:
                            cell.fill = (
                                red_fill
                                if cell.value > 0
                                else (green_fill if cell.value < 0 else PatternFill(fill_type=None))
                            )

    buf.seek(0)
    return buf.getvalue()


def color_pos_good(val):
    if isinstance(val, (int, float)) and not np.isnan(val):
        if val > 0:
            return "background-color: #dcfce7; color: #166534;"
        if val < 0:
            return "background-color: #fee2e2; color: #991b1b;"
    return ""


def color_neg_good(val):
    if isinstance(val, (int, float)) and not np.isnan(val):
        if val > 0:
            return "background-color: #fee2e2; color: #991b1b;"
        if val < 0:
            return "background-color: #dcfce7; color: #166534;"
    return ""


# --- Session State Init ---
if "active_branch" not in st.session_state:
    st.session_state.active_branch = DEFAULT_BRANCH
if "base_df" not in st.session_state:
    st.session_state.base_df = make_empty_df(3)
if "editor_ver" not in st.session_state:
    st.session_state.editor_ver = 0
if "last_uploaded_id" not in st.session_state:
    st.session_state.last_uploaded_id = None
if "upload_meta" not in st.session_state:
    st.session_state.upload_meta = None
if "upload_status" not in st.session_state:
    st.session_state.upload_status = None
if "edit_audit_log" not in st.session_state:
    st.session_state.edit_audit_log = []
if "preview_file_obj" not in st.session_state:
    st.session_state.preview_file_obj = None

st.title("📊 Periodical Progress AI Dashboard")

# --- File Upload & Snapshot Restore ---
u_col, s_col = st.columns([2, 1])
with u_col:
    uploaded = st.file_uploader(
        "যেকোনো ফাইল আপলোড করুন (.xls / HTML-xls / .xlsx / .csv / .pdf / .html / .txt / .json / ছবি)",
        type=["xls", "xlsx", "csv", "pdf", "html", "htm", "txt", "md", "log", "json", "png", "jpg", "jpeg", "webp"],
    )
with s_col:
    snap_file = st.file_uploader("স্ন্যাপশট পুনরুদ্ধার করুন (.json)", type=["json"], key="snapshot_loader")
    if snap_file is not None:
        try:
            payload = json.loads(snap_file.getvalue().decode("utf-8"))
            if isinstance(payload, dict) and "rows" in payload:
                st.session_state.active_branch = payload.get("branch") or DEFAULT_BRANCH
                st.session_state.base_df = enforce_dtypes(pd.DataFrame(payload.get("rows", [])))
                st.session_state.edit_audit_log = payload.get("audit_log", [])
                st.session_state.editor_ver += 1
                append_audit_log("Snapshot Restore", snap_file.name)
                st.success("স্ন্যাপশট সফলভাবে পুনরুদ্ধার হয়েছে।")
        except Exception as e:
            st.error(f"স্ন্যাপশট লোড করা যায়নি: {e}")

if uploaded is not None:
    st.session_state.preview_file_obj = uploaded
    file_id = f"{uploaded.name}:{uploaded.size}"
    if st.session_state.last_uploaded_id != file_id:
        st.session_state.last_uploaded_id = file_id
        try:
            parsed_df, meta = parse_uploaded_file(uploaded)
            st.session_state.base_df = enforce_dtypes(parsed_df)
            st.session_state.upload_meta = meta
            if meta.get("branch"):
                st.session_state.active_branch = meta["branch"]
            st.session_state.editor_ver += 1
            st.session_state.upload_status = ("success", f"পার্স সফল: {len(parsed_df)} জন FO লোড হয়েছে।")
            append_audit_log("File Upload", f"{uploaded.name} ({len(parsed_df)} rows)")
        except Exception as e:
            st.session_state.upload_meta = {"file_name": uploaded.name, "size_kb": round(uploaded.size / 1024, 2)}
            st.session_state.upload_status = ("warning", str(e))
            append_audit_log("Preview Only Upload", f"{uploaded.name} — {e}")

# --- Sidebar Controls ---
with st.sidebar:
    st.header("নিয়ন্ত্রণ প্যানেল")
    branch_input = st.text_input("ব্রাঞ্চের নাম", value=st.session_state.active_branch)
    st.session_state.active_branch = branch_input.strip() or DEFAULT_BRANCH

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        if st.button("ডেমো ডেটা", use_container_width=True):
            st.session_state.base_df = enforce_dtypes(pd.DataFrame(DEMO_ROWS))
            st.session_state.editor_ver += 1
            st.session_state.upload_status = ("info", "ডেমো ডেটা লোড হয়েছে।")
            append_audit_log("Load Demo", "3 demo FOs")
            st.rerun()
    with col_b2:
        if st.button("সম্পূর্ণ ক্লিয়ার", use_container_width=True):
            st.session_state.base_df = make_empty_df(3)
            st.session_state.editor_ver += 1
            st.session_state.upload_status = ("info", "সব ডেটা ক্লিয়ার করা হয়েছে।")
            append_audit_log("Clear All", "Reset to empty table")
            st.rerun()

    st.divider()
    st.subheader("অডিট ও স্ন্যাপশট")
    st.caption(f"মোট এডিট লগ: {len(st.session_state.edit_audit_log)}")
    snapshot_payload = json.dumps(
        {
            "branch": st.session_state.active_branch,
            "saved_at": datetime.now().isoformat(),
            "rows": st.session_state.base_df.to_dict(orient="records"),
            "audit_log": st.session_state.edit_audit_log,
        },
        ensure_ascii=False,
        indent=2,
    )
    st.download_button(
        "স্ন্যাপশট সংরক্ষণ (.json)",
        data=snapshot_payload.encode("utf-8"),
        file_name=f"{st.session_state.active_branch.replace(' ', '_')}_snapshot.json",
        mime="application/json",
        use_container_width=True,
    )

# --- Upload Status Banner ---
if st.session_state.upload_status:
    lvl, msg = st.session_state.upload_status
    getattr(st, lvl)(msg)

if st.session_state.upload_meta:
    meta = st.session_state.upload_meta
    info_parts = [f"**ফাইল:** {meta.get('file_name', '-')}", f"**সাইজ:** {meta.get('size_kb', '-')} KB"]
    if meta.get("reporting_date"):
        info_parts.append(f"**রিপোর্টিং তারিখ:** {meta['reporting_date']}")
    if meta.get("active_sheet"):
        info_parts.append(f"**শিট:** {meta['active_sheet']}")
    st.caption(" | ".join(info_parts))

if st.session_state.preview_file_obj is not None:
    with st.expander("মূল ফাইল প্রিভিউ (Universal Viewer)", expanded=False):
        render_universal_preview(st.session_state.preview_file_obj)

# --- Editable Input Table ---
st.subheader("১. ডেটা ইনপুট ও সরাসরি এডিট (২ দশমিক স্থান)")
editor_key = f"fo_editor_{st.session_state.editor_ver}"

column_config = {
    "FO_Code": st.column_config.TextColumn("FO Code"),
    "FO_Name": st.column_config.TextColumn("FO Name"),
}
for col in NUMERIC_COLS:
    column_config[col] = st.column_config.NumberColumn(col, format="%.2f")

st.data_editor(
    st.session_state.base_df,
    key=editor_key,
    num_rows="dynamic",
    use_container_width=True,
    column_config=column_config,
)

editor_state = st.session_state.get(editor_key)
working_df = apply_editor_delta(st.session_state.base_df, editor_state)

c_save1, c_save2, _ = st.columns([1.2, 1.2, 3])
with c_save1:
    if st.button("এডিট সংরক্ষণ করুন (Commit)", type="primary", use_container_width=True):
        st.session_state.base_df = working_df.copy()
        st.session_state.editor_ver += 1
        append_audit_log("Commit Edits", f"{len(working_df)} rows saved")
        st.success("এডিট সংরক্ষণ হয়েছে।")
        st.rerun()
with c_save2:
    if st.button("নতুন খালি সারি যোগ করুন", use_container_width=True):
        st.session_state.base_df = pd.concat([working_df, make_empty_df(1)], ignore_index=True)
        st.session_state.editor_ver += 1
        append_audit_log("Add Row", "Added 1 empty row")
        st.rerun()

for warn in validate_inputs(working_df):
    st.warning(warn)

# --- Calculations ---
comp = compute_comparison(working_df)
ml_df = run_ml_suite(comp)
due_df = comp[["FO_Code", "FO_Name", "Due_Prev", "Due_Curr", "Due_Diff", "PAR_Prev", "PAR_Curr", "PAR_Diff"]].copy()
audit_df = pd.DataFrame(st.session_state.edit_audit_log) if st.session_state.edit_audit_log else pd.DataFrame(
    columns=["Timestamp", "Branch", "Action", "Detail"]
)

# --- KPI Cards ---
st.subheader(f"২. সারসংক্ষেপ — {st.session_state.active_branch}")
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("সদস্য (বর্তমান)", f"{comp['Member_Curr'].sum():,.0f}", f"{comp['Member_Diff'].sum():+.0f}")
k2.metric("ঋণী (বর্তমান)", f"{comp['Borrower_Curr'].sum():,.0f}", f"{comp['Borrower_Diff'].sum():+.0f}")
k3.metric("সঞ্চয়", f"{comp['Savings_Curr'].sum():,.2f}", f"{comp['Savings_Diff'].sum():+,.2f}")
k4.metric("ঋণস্থিতি", f"{comp['Loan_Curr'].sum():,.2f}", f"{comp['Loan_Diff'].sum():+,.2f}")
k5.metric("বকেয়া (Due)", f"{comp['Due_Curr'].sum():,.2f}", f"{comp['Due_Diff'].sum():+,.2f}")
k6.metric("গড় OTR / PAR", f"{comp['OTR_Curr'].mean():.2f}%", f"PAR {comp['PAR_Curr'].mean():.2f}%")

# --- Tabs ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "তুলনামূলক টেবিল",
    "বকেয়া ও PAR বিশ্লেষণ",
    "ML স্যুট (Risk/Anomaly/Cluster)",
    "AI পরামর্শ ও অডিট",
    "এক্সপোর্ট ও প্রশ্নোত্তর",
])

with tab1:
    pos_cols = [c for c in ["Member_Diff", "Borrower_Diff", "Savings_Diff", "Loan_Diff", "OTR_Diff"] if c in comp.columns]
    neg_cols = [c for c in ["PAR_Diff"] if c in comp.columns]
    styled_comp = (
        comp.style
        .format({c: "{:.2f}" for c in comp.select_dtypes(include=[np.number]).columns})
        .map(color_pos_good, subset=pos_cols)
        .map(color_neg_good, subset=neg_cols)
    )
    st.dataframe(styled_comp, use_container_width=True, hide_index=True)

with tab2:
    styled_due = (
        due_df.style
        .format({c: "{:.2f}" for c in due_df.select_dtypes(include=[np.number]).columns})
        .map(color_neg_good, subset=["Due_Diff", "PAR_Diff"])
    )
    st.dataframe(styled_due, use_container_width=True, hide_index=True)

with tab3:
    styled_ml = ml_df.style.format(
        {c: "{:.2f}" for c in ["OTR_Curr", "PAR_Curr", "Due_Curr", "Loan_Diff", "Savings_Diff", "Risk_Score_0_100", "Projected_Next_OTR"]}
    )
    st.dataframe(styled_ml, use_container_width=True, hide_index=True)

with tab4:
    st.markdown("### AI ফিল্ড-অফিসার ভিত্তিক পরামর্শ")
    st.markdown(generate_llm_advice(st.session_state.active_branch, comp, ml_df))
    st.divider()
    st.markdown("### ডেটা সামঞ্জস্য অডিট")
    for line in run_consistency_audit(comp):
        st.markdown(line)
    st.divider()
    st.markdown("### এডিট অডিট লগ")
    st.dataframe(audit_df, use_container_width=True, hide_index=True)

with tab5:
    st.markdown("### WhatsApp সারসংক্ষেপ")
    wa_text = build_whatsapp_summary(st.session_state.active_branch, comp, ml_df)
    st.code(wa_text, language="text")

    excel_bytes = build_excel_export(st.session_state.active_branch, working_df, comp, due_df, ml_df, audit_df)
    if excel_bytes:
        st.download_button(
            "Excel রিপোর্ট ডাউনলোড (.xlsx)",
            data=excel_bytes,
            file_name=f"{st.session_state.active_branch.replace(' ', '_')}_Periodical_Progress.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    st.divider()
    st.markdown("### শিট নিয়ে প্রশ্ন করুন")
    q = st.text_input("যেমন: সবচেয়ে বেশি বকেয়া কার? বা কোন FO-এর ঝুঁকি সবচেয়ে বেশি?")
    if q:
        st.info(answer_sheet_question(q, comp, ml_df))
