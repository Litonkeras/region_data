import os
import re
import json
import hashlib
import sqlite3
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

import requests
import openpyxl
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="খুলশী রিজিওন | Jan-26–Dec-29 ড্যাশবোর্ড",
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
# Persistent Storage Setup (SQLite Cache + Supabase Cloud)
# ---------------------------------------------------------
STORAGE_DIR = "saved_data"
SAVED_FILE = os.path.join(STORAGE_DIR, "uploaded_report.xlsx")
META_FILE = os.path.join(STORAGE_DIR, "meta.json")
DB_FILE = os.path.join(STORAGE_DIR, "khulshi_dashboard.db")
os.makedirs(STORAGE_DIR, exist_ok=True)

PERCENT_METRICS = {"OTR", "PAR"}
LOWER_IS_BETTER = {"Due", "Total Due", "PAR", "Savings Refund", "Total Expense"}

METRIC_ORDER = [
    "Samity", "Member", "Borrower", "Disbursment", "Loan Collection",
    "Outstanding", "Savings Collection", "Savings Refund", "Savings Balance",
    "Due", "Total Due", "OTR", "PAR", "FDR",
    "Total Income", "Total Expense", "Profit",
]

BN_MONTH_MAP = {
    "জানুয়ারি": 1, "জানুয়ারী": 1, "জানুয়ারি": 1,
    "ফেব্রুয়ারি": 2, "ফেব্রুয়ারী": 2, "ফেব্রুয়ারি": 2,
    "মার্চ": 3, "এপ্রিল": 4, "মে": 5, "জুন": 6,
    "জুলাই": 7, "আগস্ট": 8, "সেপ্টেম্বর": 9,
    "অক্টোবর": 10, "নভেম্বর": 11, "ডিসেম্বর": 12,
}
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def build_fiscal_months(start_year=2026, start_month=1, end_year=2029, end_month=12):
    dates = pd.date_range(
        start=datetime(start_year, start_month, 1),
        end=datetime(end_year, end_month, 1),
        freq="MS",
    )
    return list(dates), {dt.strftime("%b-%y"): dt.to_pydatetime() for dt in dates}


RANGE_DATES, RANGE_LABEL_TO_DATE = build_fiscal_months(2026, 1, 2029, 12)
RANGE_LABELS = [dt.strftime("%b-%y") for dt in RANGE_DATES]


def get_dropdown_months(db_months):
    merged = list(dict.fromkeys(RANGE_LABELS + list(db_months or [])))
    return sorted(merged, key=lambda lbl: RANGE_LABEL_TO_DATE.get(lbl, datetime(2099, 12, 1)))


def safe_index(options, value, fallback=0):
    try:
        return options.index(value)
    except ValueError:
        return min(max(fallback, 0), len(options) - 1)


def sync_compare_months(options, prev_default, latest_default, data_sig=""):
    if not options:
        return
    prev_val = prev_default if prev_default in options else options[0]
    latest_val = latest_default if latest_default in options else options[-1]

    if st.session_state.get("comp_data_sig") != data_sig:
        st.session_state["comp_data_sig"] = data_sig
        st.session_state["comp_m1"] = prev_val
        st.session_state["comp_m2"] = latest_val
        return

    if "comp_m1" not in st.session_state or st.session_state["comp_m1"] not in options:
        st.session_state["comp_m1"] = prev_val
    if "comp_m2" not in st.session_state or st.session_state["comp_m2"] not in options:
        st.session_state["comp_m2"] = latest_val


def reset_compare_months(options, prev_default, latest_default, data_sig):
    st.session_state["comp_data_sig"] = data_sig
    st.session_state["comp_m1"] = prev_default if prev_default in options else options[0]
    st.session_state["comp_m2"] = latest_default if latest_default in options else options[-1]


def parse_bangla_month_text(text):
    cleaned = text.translate(BN_DIGITS).strip()
    for bn_name, m_num in BN_MONTH_MAP.items():
        if bn_name in cleaned:
            yr_match = re.search(r"(20\d{2}|\d{2})", cleaned)
            if yr_match:
                yr_raw = int(yr_match.group(1))
                year = yr_raw if yr_raw >= 100 else 2000 + yr_raw
                return datetime(year, m_num, 1)
    return None


def normalize_month_label_and_date(raw_month, raw_date=None, fallback_idx=0):
    if isinstance(raw_date, (datetime, pd.Timestamp)):
        dt = pd.Timestamp(raw_date).to_pydatetime().replace(day=1)
        return dt.strftime("%b-%y"), dt
    if isinstance(raw_month, (datetime, pd.Timestamp)):
        dt = pd.Timestamp(raw_month).to_pydatetime().replace(day=1)
        return dt.strftime("%b-%y"), dt

    if raw_month is not None:
        s = str(raw_month).strip()
        if s in RANGE_LABEL_TO_DATE:
            return s, RANGE_LABEL_TO_DATE[s]
        bn_dt = parse_bangla_month_text(s)
        if bn_dt is not None:
            return bn_dt.strftime("%b-%y"), bn_dt
        for fmt in ("%b-%y", "%B-%y", "%b %y", "%Y-%m-%d", "%Y-%m", "%d/%m/%Y", "%m/%d/%Y"):
            try:
                parsed = datetime.strptime(s, fmt).replace(day=1)
                return parsed.strftime("%b-%y"), parsed
            except ValueError:
                continue

    if raw_date is not None and str(raw_date).strip() != "":
        try:
            parsed = pd.to_datetime(raw_date).to_pydatetime().replace(day=1)
            return parsed.strftime("%b-%y"), parsed
        except Exception:
            pass

    fallback_dt = RANGE_DATES[min(fallback_idx, len(RANGE_DATES) - 1)].to_pydatetime()
    return fallback_dt.strftime("%b-%y"), fallback_dt


def to_float(val):
    if val is None or (
        isinstance(val, str)
        and val.strip() in ("", "#DIV/0!", "-", "#VALUE!", "#REF!", "#NAME?", "N/A", "None")
    ):
        return np.nan
    try:
        if isinstance(val, str):
            val = val.replace(",", "").replace("%", "").strip()
        return float(val)
    except (ValueError, TypeError):
        return np.nan


# ---------------------------------------------------------
# Supabase Cloud Sync Helpers
# ---------------------------------------------------------
def get_supabase_config():
    try:
        sec = st.secrets["supabase"]
        url = str(sec["url"]).rstrip("/")
        key = str(sec["key"])
        if url and key:
            return url, key
    except Exception:
        pass
    return None, None


def supabase_enabled():
    url, key = get_supabase_config()
    return bool(url and key)


def supabase_headers(key, prefer="resolution=merge-duplicates"):
    return {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Prefer": prefer,
    }


def push_records_to_supabase(rows):
    url, key = get_supabase_config()
    if not supabase_enabled() or not rows:
        return False, "Supabase configured নয়"
    payload = [
        {
            "month_label": m_lbl,
            "month_date": m_dt,
            "branch": br,
            "data_json": json.loads(d_json) if isinstance(d_json, str) else d_json,
            "updated_at": upd_at,
        }
        for m_lbl, m_dt, br, d_json, upd_at in rows
    ]
    resp = requests.post(
        f"{url}/rest/v1/branch_records?on_conflict=month_label,branch",
        headers=supabase_headers(key),
        json=payload,
        timeout=20,
    )
    return resp.ok, resp.text


def push_meta_to_supabase(targets_dict, metrics_list):
    url, key = get_supabase_config()
    if not supabase_enabled():
        return
    if targets_dict:
        t_payload = [{"metric": k, "target_val": float(v)} for k, v in targets_dict.items()]
        requests.post(
            f"{url}/rest/v1/targets?on_conflict=metric",
            headers=supabase_headers(key),
            json=t_payload,
            timeout=20,
        )
    if metrics_list:
        m_payload = [{"idx_order": i, "metric": m} for i, m in enumerate(metrics_list)]
        requests.post(
            f"{url}/rest/v1/metric_list?on_conflict=metric",
            headers=supabase_headers(key),
            json=m_payload,
            timeout=20,
        )


def pull_from_supabase_to_sqlite():
    url, key = get_supabase_config()
    if not supabase_enabled():
        return False

    resp = requests.get(
        f"{url}/rest/v1/branch_records?select=month_label,month_date,branch,data_json,updated_at",
        headers={"apikey": key, "Authorization": f"Bearer {key}"},
        timeout=20,
    )
    if not resp.ok:
        return False
    remote_rows = resp.json()
    if not remote_rows:
        return False

    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    for r in remote_rows:
        d_str = r["data_json"] if isinstance(r["data_json"], str) else json.dumps(r["data_json"])
        cur.execute("""
            INSERT INTO branch_records (month_label, month_date, branch, data_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(month_label, branch) DO UPDATE SET
                month_date = excluded.month_date,
                data_json = excluded.data_json,
                updated_at = excluded.updated_at
        """, (
            r["month_label"],
            r["month_date"],
            r["branch"],
            d_str,
            r.get("updated_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ))

    t_resp = requests.get(
        f"{url}/rest/v1/targets?select=metric,target_val",
        headers={"apikey": key, "Authorization": f"Bearer {key}"},
        timeout=20,
    )
    if t_resp.ok:
        for t in t_resp.json():
            cur.execute("""
                INSERT INTO targets (metric, target_val) VALUES (?, ?)
                ON CONFLICT(metric) DO UPDATE SET target_val = excluded.target_val
            """, (t["metric"], float(t["target_val"])))

    m_resp = requests.get(
        f"{url}/rest/v1/metric_list?select=idx_order,metric&order=idx_order.asc",
        headers={"apikey": key, "Authorization": f"Bearer {key}"},
        timeout=20,
    )
    if m_resp.ok and m_resp.json():
        cur.execute("DELETE FROM metric_list")
        for m in m_resp.json():
            cur.execute(
                "INSERT OR IGNORE INTO metric_list (idx_order, metric) VALUES (?, ?)",
                (int(m["idx_order"]), m["metric"]),
            )

    conn.commit()
    conn.close()
    return True


def clear_supabase_data():
    url, key = get_supabase_config()
    if not supabase_enabled():
        return
    headers = {"apikey": key, "Authorization": f"Bearer {key}"}
    for tbl, col in (("branch_records", "branch"), ("targets", "metric"), ("metric_list", "metric")):
        requests.delete(f"{url}/rest/v1/{tbl}?{col}=not.is.null", headers=headers, timeout=20)


# ---------------------------------------------------------
# SQLite Database Operations
# ---------------------------------------------------------
def init_db():
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS branch_records (
            month_label TEXT NOT NULL,
            month_date TEXT NOT NULL,
            branch TEXT NOT NULL,
            data_json TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (month_label, branch)
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS targets (
            metric TEXT PRIMARY KEY,
            target_val REAL NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS metric_list (
            idx_order INTEGER PRIMARY KEY,
            metric TEXT UNIQUE NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def has_db_data():
    conn = sqlite3.connect(DB_FILE)
    cnt = conn.execute("SELECT COUNT(*) FROM branch_records").fetchone()[0]
    conn.close()
    return cnt > 0


def compute_bytes_sha256(data_bytes):
    return hashlib.sha256(data_bytes).hexdigest()


def save_uploaded_file(uploaded_file):
    raw_bytes = uploaded_file.getvalue()
    file_hash = compute_bytes_sha256(raw_bytes)
    with open(SAVED_FILE, "wb") as f:
        f.write(raw_bytes)
    meta = {
        "filename": uploaded_file.name,
        "uploaded_at": datetime.now().strftime("%Y-%m-%d %I:%M:%S %p"),
        "size_kb": round(len(raw_bytes) / 1024, 1),
        "sha256": file_hash,
    }
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return file_hash


def get_saved_meta():
    if os.path.exists(META_FILE):
        try:
            with open(META_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def delete_all_data(wipe_cloud=False):
    for path in (SAVED_FILE, META_FILE, DB_FILE):
        if os.path.exists(path):
            os.remove(path)
    init_db()
    if wipe_cloud:
        clear_supabase_data()


def parse_excel_data(filepath):
    wb = openpyxl.load_workbook(filepath, data_only=True)
    if "ডাটা ইনপুট" not in wb.sheetnames:
        raise ValueError("ফাইলে 'ডাটা ইনপুট' শিটটি পাওয়া যায়নি!")

    ws = wb["ডাটা ইনপুট"]
    records = []
    months_seen = []
    missing_formula_cache = False

    r = 1
    max_r = ws.max_row
    while r <= max_r:
        cell_a = ws.cell(r, 1).value
        cell_b = ws.cell(r, 2).value
        if isinstance(cell_a, (datetime, pd.Timestamp)) or (
            isinstance(cell_b, str) and cell_b.strip().lower() == "branch name"
        ):
            month_label, month_sort = normalize_month_label_and_date(
                raw_month=cell_a,
                raw_date=cell_a if isinstance(cell_a, (datetime, pd.Timestamp)) else None,
                fallback_idx=len(months_seen),
            )
            if month_label not in months_seen:
                months_seen.append(month_label)

            headers = {
                c: str(ws.cell(r, c).value).strip()
                for c in range(3, ws.max_column + 1)
                if ws.cell(r, c).value is not None and str(ws.cell(r, c).value).strip() != ""
            }

            br_r = r + 1
            while br_r <= max_r:
                b_name = ws.cell(br_r, 2).value
                if b_name is None:
                    break
                b_str = str(b_name).strip()
                if b_str == "" or b_str.lower() in ("branch name", "total"):
                    break

                row_dict = {"Month": month_label, "MonthDate": month_sort, "Branch": b_str}
                for c, h_name in headers.items():
                    raw_val = ws.cell(br_r, c).value
                    if isinstance(raw_val, str) and raw_val.startswith("="):
                        missing_formula_cache = True
                        row_dict[h_name] = np.nan
                    else:
                        row_dict[h_name] = to_float(raw_val)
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

    targets = {}
    if "মাসিক সারসংক্ষেপ" in wb.sheetnames:
        ws_sum = wb["মাসিক সারসংক্ষেপ"]
        for rr in range(3, ws_sum.max_row + 1):
            comp = ws_sum.cell(rr, 1).value
            tgt = ws_sum.cell(rr, 15).value
            if isinstance(comp, str):
                t_val = to_float(tgt)
                if not np.isnan(t_val):
                    targets[comp.strip()] = t_val

    return df_branch, metrics, targets, missing_formula_cache


def import_excel_to_db(filepath, mode="merge"):
    df_branch, metrics, targets, missing_cache = parse_excel_data(filepath)
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()

    if mode == "replace":
        cur.execute("DELETE FROM branch_records")
        clear_supabase_data()

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    existing_map = {}
    if mode == "fill_only":
        for m_lbl, br, d_json in cur.execute("SELECT month_label, branch, data_json FROM branch_records"):
            existing_map[(m_lbl, br)] = json.loads(d_json)

    synced_rows = []
    for _, row in df_branch.iterrows():
        m_lbl, m_dt = normalize_month_label_and_date(row.get("Month"), row.get("MonthDate"))
        m_date = pd.Timestamp(m_dt).strftime("%Y-%m-%d")
        br = str(row["Branch"]).strip()
        payload = {
            m: (None if np.isnan(to_float(row.get(m, np.nan))) else to_float(row.get(m, np.nan)))
            for m in metrics
        }

        if mode == "fill_only" and (m_lbl, br) in existing_map:
            old_payload = existing_map[(m_lbl, br)]
            for k, v in payload.items():
                old_v = old_payload.get(k)
                if old_v is None or (isinstance(old_v, (int, float)) and old_v == 0 and v not in (None, 0)):
                    old_payload[k] = v
            payload = old_payload

        d_json = json.dumps(payload)
        cur.execute("""
            INSERT INTO branch_records (month_label, month_date, branch, data_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(month_label, branch) DO UPDATE SET
                month_date = excluded.month_date,
                data_json = excluded.data_json,
                updated_at = excluded.updated_at
        """, (m_lbl, m_date, br, d_json, now_str))
        synced_rows.append((m_lbl, m_date, br, d_json, now_str))

    for k, v in targets.items():
        cur.execute("""
            INSERT INTO targets (metric, target_val) VALUES (?, ?)
            ON CONFLICT(metric) DO UPDATE SET target_val = excluded.target_val
        """, (k, float(v)))

    existing_metrics = [r[0] for r in cur.execute("SELECT metric FROM metric_list ORDER BY idx_order")]
    merged_metrics = existing_metrics + [m for m in metrics if m not in existing_metrics]
    cur.execute("DELETE FROM metric_list")
    for idx, m in enumerate(merged_metrics):
        cur.execute("INSERT INTO metric_list (idx_order, metric) VALUES (?, ?)", (idx, m))

    conn.commit()
    conn.close()

    ok, err = push_records_to_supabase(synced_rows)
    if ok:
        push_meta_to_supabase(targets, merged_metrics)
    return missing_cache, ok, err


def compute_weighted_or_mean_monthly(df_branch, metrics):
    rows = []
    for (m_lbl, m_dt), grp in df_branch.groupby(["Month", "MonthDate"], sort=True):
        rec = {"Month": m_lbl, "MonthDate": m_dt}
        weights = pd.to_numeric(grp["Outstanding"], errors="coerce") if "Outstanding" in grp.columns else None

        for m in metrics:
            if m not in grp.columns:
                continue
            vals = pd.to_numeric(grp[m], errors="coerce")
            if m in PERCENT_METRICS:
                if weights is not None:
                    mask = vals.notna() & weights.notna() & (weights > 0)
                    if mask.any() and weights[mask].sum() > 0:
                        rec[m] = float(np.average(vals[mask], weights=weights[mask]))
                        continue
                rec[m] = float(vals.mean()) if vals.notna().any() else np.nan
            else:
                rec[m] = float(vals.sum(min_count=1)) if vals.notna().any() else np.nan
        rows.append(rec)

    return pd.DataFrame(rows).sort_values("MonthDate").reset_index(drop=True)


def load_from_db():
    conn = sqlite3.connect(DB_FILE)
    rows = conn.execute(
        "SELECT month_label, month_date, branch, data_json, updated_at FROM branch_records"
    ).fetchall()
    metrics = [r[0] for r in conn.execute("SELECT metric FROM metric_list ORDER BY idx_order").fetchall()]
    targets = dict(conn.execute("SELECT metric, target_val FROM targets").fetchall())
    conn.close()

    if not rows:
        return pd.DataFrame(), pd.DataFrame(), [], [], {}, None

    records = []
    latest_out_ts = ""
    latest_out_month = None

    for m_lbl, m_date, br, d_json, upd_at in rows:
        norm_lbl, norm_dt = normalize_month_label_and_date(m_lbl, m_date)
        payload = json.loads(d_json)
        out_val = to_float(payload.get("Outstanding", np.nan))

        if not np.isnan(out_val) and out_val > 0:
            upd_key = f"{upd_at or ''}|{pd.Timestamp(norm_dt).strftime('%Y-%m-%d')}"
            if upd_key > latest_out_ts:
                latest_out_ts = upd_key
                latest_out_month = norm_lbl

        rec = {"Month": norm_lbl, "MonthDate": pd.Timestamp(norm_dt), "Branch": br}
        rec.update(payload)
        records.append(rec)

    df_branch = pd.DataFrame(records)
    if not metrics:
        metrics = [m for m in METRIC_ORDER if m in df_branch.columns]

    df_monthly = compute_weighted_or_mean_monthly(df_branch, metrics)
    df_branch = df_branch.sort_values(["MonthDate", "Branch"]).reset_index(drop=True)
    return df_branch, df_monthly, df_monthly["Month"].tolist(), metrics, targets, latest_out_month


def upsert_branch_rows(df_rows, metrics):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    synced_rows = []

    for _, row in df_rows.iterrows():
        br = str(row.get("Branch", "")).strip()
        if not br:
            continue
        m_lbl, m_dt = normalize_month_label_and_date(row.get("Month"), row.get("MonthDate"))
        m_date = pd.Timestamp(m_dt).strftime("%Y-%m-%d")

        payload = {}
        for m in metrics:
            raw_val = row.get(m, np.nan)
            if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
                payload[m] = None
            else:
                val = to_float(raw_val)
                payload[m] = None if np.isnan(val) else val

        d_json = json.dumps(payload)
        cur.execute("""
            INSERT INTO branch_records (month_label, month_date, branch, data_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(month_label, branch) DO UPDATE SET
                month_date = excluded.month_date,
                data_json = excluded.data_json,
                updated_at = excluded.updated_at
        """, (m_lbl, m_date, br, d_json, now_str))
        synced_rows.append((m_lbl, m_date, br, d_json, now_str))

    conn.commit()
    conn.close()
    return push_records_to_supabase(synced_rows)


# ---------------------------------------------------------
# Formatting & Styling Helpers
# ---------------------------------------------------------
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
        return (
            "background-color: #dcfce7; color: #166534; font-weight: 600;"
            if is_good
            else "background-color: #fee2e2; color: #991b1b; font-weight: 600;"
        )

    def apply_row_style(row):
        styles = [""] * len(row)
        metric = row["কম্পোনেন্ট (Metric)"]
        for i, col in enumerate(row.index):
            if col in ("পার্থক্য (Diff)", "পরিবর্তন (%)"):
                styles[i] = color_diff(row["_raw_diff"], metric)
        return styles

    return df.style.apply(apply_row_style, axis=1).hide(axis="columns", subset=["_raw_diff"])


init_db()

# Startup Cloud Hydrate (যদি লোকাল SQLite খালি থাকে)
if not has_db_data() and supabase_enabled() and not st.session_state.get("cloud_hydrated"):
    st.session_state["cloud_hydrated"] = True
    pull_from_supabase_to_sqlite()

# ---------------------------------------------------------
# Sidebar: Persistent Upload, Cloud Sync & Safe Merge
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 📂 ফাইল ও ডেটা ম্যানেজমেন্ট")
    if supabase_enabled():
        st.success("☁️ Supabase ক্লাউড সিঙ্ক সক্রিয়")
        if st.button("🔄 ক্লাউড থেকে সর্বশেষ ডেটা আনুন", use_container_width=True):
            if pull_from_supabase_to_sqlite():
                st.session_state.pop("last_out_sig", None)
                st.success("ক্লাউড থেকে ডেটা সিঙ্ক হয়েছে!")
                st.rerun()
            else:
                st.warning("ক্লাউডে কোনো ডেটা পাওয়া যায়নি বা সিঙ্ক ব্যর্থ হয়েছে।")
    else:
        st.info("ℹ️ লোকাল SQLite মোড (Secrets-এ Supabase দিলে সব ডিভাইসে অপরিবর্তিত থাকবে)")

    meta = get_saved_meta()
    if meta:
        st.caption(f"সর্বশেষ ফাইল: {meta['filename']} ({meta['uploaded_at']})")

    import_mode = st.radio(
        "নতুন Excel আপলোড করলে কী হবে?",
        options=["merge", "fill_only", "replace"],
        format_func=lambda x: {
            "merge": "Safe Merge (আগের ডেটা রেখে আপডেট)",
            "fill_only": "Fill Missing Only (ম্যানুয়াল এডিট অক্ষত)",
            "replace": "Replace All (সব মুছে নতুন ডেটা)",
        }[x],
        index=0,
    )

    uploaded_file = st.file_uploader(
        "Excel ফাইল আপলোড বা আপডেট করুন (.xlsx)",
        type=["xlsx", "xls"],
        key="excel_uploader",
    )
    if uploaded_file is not None:
        file_hash = compute_bytes_sha256(uploaded_file.getvalue())
        file_sig = f"{file_hash}_{import_mode}"
        if st.session_state.get("last_imported_sig") != file_sig:
            save_uploaded_file(uploaded_file)
            try:
                missing_cache, cloud_ok, cloud_err = import_excel_to_db(SAVED_FILE, mode=import_mode)
                st.session_state["last_imported_sig"] = file_sig
                st.session_state.pop("last_out_sig", None)
                st.success("ডেটাবেসে সফলভাবে সংরক্ষিত হয়েছে!")
                if supabase_enabled() and not cloud_ok:
                    st.warning(f"লোকাল DB সেভ হয়েছে, কিন্তু ক্লাউড সিঙ্ক হয়নি: {cloud_err}")
                if missing_cache:
                    st.warning("Excel-এ কিছু ফর্মুলার cached value পাওয়া যায়নি; প্রয়োজনে টেবিল/ফর্ম থেকে এডিট করুন।")
                st.rerun()
            except Exception as e:
                st.error(f"ইমপোর্ট সমস্যা: {e}")

    st.markdown("---")
    confirm_delete = st.checkbox("আমি নিশ্চিত, সব ডেটা মুছে ফেলতে চাই", key="confirm_delete_cb")
    wipe_cloud = st.checkbox("ক্লাউড (Supabase) ডেটাও মুছে ফেলুন", value=False, key="wipe_cloud_cb")
    if st.button("🗑️ সব ডেটা মুছে ফেলুন", type="secondary", use_container_width=True, disabled=not confirm_delete):
        delete_all_data(wipe_cloud=wipe_cloud)
        for k in ("last_imported_sig", "last_out_sig", "selected_month_kpi", "comp_data_sig", "comp_m1", "comp_m2"):
            st.session_state.pop(k, None)
        st.rerun()

# ---------------------------------------------------------
# Main Header
# ---------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>📊 খুলশী রিজিওন | পারফরম্যান্স ড্যাশবোর্ড (Jan-26 – Dec-29)</h1>
        <p>মাসিক ও ব্রাঞ্চ-ভিত্তিক বিশ্লেষণ, ক্লাউড-সুরক্ষিত সংরক্ষণ ও এডিট সুবিধা (৪৮ মাসের সময়সীমা)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not has_db_data():
    st.markdown(
        """
        ### শুরু করার নিয়ম:

        1. বাম পাশের সাইডবার থেকে আপনার Excel ফাইল আপলোড করুন (অথবা Supabase-এ আগে থেকে ডেটা থাকলে স্বয়ংক্রিয়ভাবে লোড হবে)।
        2. সর্বশেষ যে মাসে **Outstanding** ডেটা যুক্ত বা এডিট করবেন, হোম পেজ স্বয়ংক্রিয়ভাবে সেই মাস দেখাবে।
        3. **ডাটা টেবিল** ট্যাব থেকে কিবোর্ড বা মোবাইল দিয়ে এডিট সেভ করলে লোকাল DB ও ক্লাউড উভয় জায়গায় আপডেট থাকবে।
        """
    )
    st.stop()

df_branch, df_monthly, ordered_months, metrics, targets, latest_out_month = load_from_db()

active_months = df_monthly.loc[df_monthly["Outstanding"].fillna(0) > 0, "Month"].tolist() or ordered_months
default_latest = latest_out_month or (active_months[-1] if active_months else "Dec-29")
default_prev = active_months[-2] if len(active_months) >= 2 else "Jan-26"
dropdown_months = get_dropdown_months(ordered_months)
all_branches = sorted(df_branch["Branch"].unique().tolist())

out_sig = f"{latest_out_month}|{len(df_branch)}"
if st.session_state.get("last_out_sig") != out_sig:
    st.session_state["last_out_sig"] = out_sig
    if default_latest in dropdown_months:
        st.session_state["selected_month_kpi"] = default_latest

data_sig = f"{len(df_branch)}|{','.join(ordered_months)}|{default_prev}|{default_latest}"

with st.sidebar:
    st.markdown("### 🎛️ ড্যাশবোর্ড ফিল্টার")
    selected_month_kpi = st.selectbox(
        "সারাংশ ও KPI এর জন্য মাস",
        options=dropdown_months,
        key="selected_month_kpi",
    )

# ---------------------------------------------------------
# Tabs
# ---------------------------------------------------------
tab_overview, tab_compare, tab_trends, tab_branch, tab_raw = st.tabs([
    "📌 একনজরে (Overview)",
    "⚖️ ২টি মাসের তুলনা",
    "📈 ট্রেন্ড চার্ট (Jan-26–Dec-29)",
    "🏢 ব্রাঞ্চ বিশ্লেষণ",
    "📋 ডাটা টেবিল ও এডিট",
])

with tab_overview:
    sel_rows = df_monthly[df_monthly["Month"] == selected_month_kpi]
    row_sel = sel_rows.iloc[0] if not sel_rows.empty else pd.Series(dtype=float)
    st.subheader(f"{selected_month_kpi} মাসের মূল সূচকসমূহ (Region Total / Weighted Avg)")
    if sel_rows.empty:
        st.info(f"{selected_month_kpi} মাসের কোনো ডেটা এখনো সংরক্ষিত নেই।")
    st.caption("OTR ও PAR সম্ভব হলে Outstanding-weighted average হিসেবে গণনা করা হয়েছে; বেস না থাকলে সাধারণ গড়।")

    kpi_cols = st.columns(4)
    kpis = [
        ("মোট সদস্য (Member)", row_sel.get("Member", np.nan), "Member", "#1e3a8a"),
        ("মোট ঋণী (Borrower)", row_sel.get("Borrower", np.nan), "Borrower", "#0284c7"),
        ("মোট ঋণ স্থিতি (Outstanding)", row_sel.get("Outstanding", np.nan), "Outstanding", "#0f766e"),
        ("মোট সঞ্চয় স্থিতি (Savings)", row_sel.get("Savings Balance", np.nan), "Savings Balance", "#047857"),
        ("মোট বকেয়া (Total Due)", row_sel.get("Total Due", np.nan), "Total Due", "#b91c1c"),
        ("OTR", row_sel.get("OTR", np.nan), "OTR", "#15803d"),
        ("PAR", row_sel.get("PAR", np.nan), "PAR", "#c2410c"),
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
    st.subheader("মাসিক সারসংক্ষেপ (Monthly Summary Table)")
    disp_cols = ["Month"] + [
        m for m in ["Member", "Borrower", "Disbursment", "Outstanding", "Savings Balance", "Due", "Total Due", "OTR", "PAR", "Profit"]
        if m in metrics
    ]
    df_sum_disp = df_monthly[disp_cols].copy()
    for m in disp_cols[1:]:
        df_sum_disp[m] = df_sum_disp[m].apply(lambda x, mk=m: fmt_num(x, mk))
    st.dataframe(df_sum_disp, use_container_width=True, hide_index=True)

with tab_compare:
    st.subheader("যেকোনো ২টি মাসের তুলনামূলক বিশ্লেষণ")
    sync_compare_months(dropdown_months, default_prev, default_latest, data_sig=data_sig)

    c1, c2, c3, c4 = st.columns([1.15, 1.15, 1.3, 0.55])
    with c1:
        month_1 = st.selectbox("১ম মাস নির্বাচন করুন (Base Month)", options=dropdown_months, key="comp_m1")
    with c2:
        month_2 = st.selectbox("২য় মাস নির্বাচন করুন (Compare Month)", options=dropdown_months, key="comp_m2")
    with c3:
        branch_filter = st.selectbox("ব্রাঞ্চ নির্বাচন করুন", options=["সকল ব্রাঞ্চ (Region Total)"] + all_branches, index=0, key="comp_branch")
    with c4:
        st.write("")
        st.write("")
        st.button(
            "↺ রিসেট",
            key="reset_comp_months",
            on_click=reset_compare_months,
            args=(dropdown_months, default_prev, default_latest, data_sig),
        )

    only_populated = st.checkbox("শুধু ডেটা থাকা কম্পোনেন্ট দেখান", value=False, key="comp_only_populated")

    if branch_filter == "সকল ব্রাঞ্চ (Region Total)":
        m1_rows = df_monthly[df_monthly["Month"] == month_1]
        m2_rows = df_monthly[df_monthly["Month"] == month_2]
        data_m1 = m1_rows.iloc[0] if not m1_rows.empty else pd.Series(dtype=float)
        data_m2 = m2_rows.iloc[0] if not m2_rows.empty else pd.Series(dtype=float)
    else:
        b_m1 = df_branch[(df_branch["Month"] == month_1) & (df_branch["Branch"] == branch_filter)]
        b_m2 = df_branch[(df_branch["Month"] == month_2) & (df_branch["Branch"] == branch_filter)]
        data_m1 = b_m1.iloc[0] if not b_m1.empty else pd.Series(dtype=float)
        data_m2 = b_m2.iloc[0] if not b_m2.empty else pd.Series(dtype=float)

    comp_rows = []
    for m in metrics:
        v1 = to_float(data_m1.get(m, np.nan))
        v2 = to_float(data_m2.get(m, np.nan))
        has_v1 = not np.isnan(v1)
        has_v2 = not np.isnan(v2)

        if only_populated and not (has_v1 or has_v2):
            continue

        if has_v1 and has_v2:
            diff = v2 - v1
            if v1 != 0:
                pct_str = f"{(diff / abs(v1)) * 100:+.2f}%"
            elif m in PERCENT_METRICS:
                pct_str = f"{diff:+.2f} pp"
            else:
                pct_str = "নতুন" if v2 != 0 else "—"
        elif has_v2 and not has_v1:
            diff = v2
            pct_str = "নতুন (Base ফাঁকা)"
        elif has_v1 and not has_v2:
            diff = -v1
            pct_str = "নেই (Compare ফাঁকা)"
        else:
            diff = np.nan
            pct_str = "—"

        diff_str = "—" if np.isnan(diff) else (f"{diff:+.2f}%" if m in PERCENT_METRICS else f"{diff:+,.0f}")

        comp_rows.append({
            "কম্পোনেন্ট (Metric)": m,
            f"{month_1}": fmt_num(v1, m),
            f"{month_2}": fmt_num(v2, m),
            "পার্থক্য (Diff)": diff_str,
            "পরিবর্তন (%)": pct_str,
            "_raw_diff": diff,
        })

    df_comp = pd.DataFrame(comp_rows)
    st.caption("সবুজ রঙ = ইতিবাচক পরিবর্তন (উন্নতি) | লাল রঙ = নেতিবাচক পরিবর্তন (সতর্কতা)। যেকোনো এক মাসে ডেটা থাকলেও তুলনা দেখানো হয়।")
    if df_comp.empty:
        st.info("নির্বাচিত শর্তে কোনো কম্পোনেন্টের ডেটা পাওয়া যায়নি।")
    else:
        st.dataframe(style_comparison_df(df_comp), use_container_width=True, hide_index=True, height=580)

    csv_export = df_comp.drop(columns=["_raw_diff"]).to_csv(index=False).encode("utf-8-sig") if not df_comp.empty else b""
    st.download_button(
        label="📥 তুলনামূলক টেবিল CSV হিসেবে ডাউনলোড করুন",
        data=csv_export,
        file_name=f"comparison_{month_1}_vs_{month_2}.csv",
        mime="text/csv",
        disabled=df_comp.empty,
    )

with tab_trends:
    st.subheader("ট্রেন্ড চার্ট (Jan-26 থেকে Dec-29)")
    trend_metric = st.selectbox("যে সূচকের ট্রেন্ড দেখতে চান:", options=metrics, index=metrics.index("Outstanding") if "Outstanding" in metrics else 0)
    fig = px.line(
        df_monthly,
        x="Month",
        y=trend_metric,
        markers=True,
        title=f"{trend_metric} — গতিপ্রকৃতি",
        template="plotly_white",
    )
    fig.update_traces(line=dict(width=3, color="#1e3a8a"), marker=dict(size=8, color="#0ea5e9"))
    fig.update_layout(height=430, xaxis_title="মাস", yaxis_title=trend_metric)
    st.plotly_chart(fig, use_container_width=True)
    if trend_metric in targets:
        st.info(f"**লক্ষ্যমাত্রা (Target):** {fmt_num(targets[trend_metric], trend_metric)}")

with tab_branch:
    st.subheader(f"ব্রাঞ্চ-ভিত্তিক তুলনা ({selected_month_kpi})")
    br_metric = st.selectbox("ব্রাঞ্চ তুলনার সূচক:", options=metrics, index=metrics.index("Outstanding") if "Outstanding" in metrics else 0, key="br_metric_sel")
    df_b_sel = df_branch[df_branch["Month"] == selected_month_kpi].copy()
    if df_b_sel.empty:
        st.info(f"{selected_month_kpi} মাসের কোনো ব্রাঞ্চ ডেটা পাওয়া যায়নি।")
    else:
        df_b_sel = df_b_sel.sort_values(br_metric, ascending=False)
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
    st.subheader("সম্পূর্ণ ডেটা টেবিল ও এডিট (কিবোর্ড ও মোবাইল)")
    edit_mode = st.radio(
        "এডিট মোড বেছে নিন:",
        ["keyboard", "mobile"],
        format_func=lambda x: "⌨️ কিবোর্ড (টেবিল এডিটর)" if x == "keyboard" else "📱 মোবাইল (ফর্ম এডিটর)",
        horizontal=True,
    )

    if edit_mode == "keyboard":
        c_m, c_b = st.columns(2)
        edit_month = c_m.selectbox("মাস নির্বাচন করুন", options=dropdown_months, index=safe_index(dropdown_months, selected_month_kpi), key="edit_m_sel")
        filter_br_raw = c_b.multiselect("ব্রাঞ্চ ফিল্টার", options=all_branches, default=all_branches, key="edit_br_multi")

        df_edit_src = df_branch[
            (df_branch["Month"] == edit_month) & (df_branch["Branch"].isin(filter_br_raw))
        ][["Month", "MonthDate", "Branch"] + metrics].copy()

        if df_edit_src.empty and all_branches:
            m_dt = RANGE_LABEL_TO_DATE.get(edit_month, datetime(2027, 1, 1))
            df_edit_src = pd.DataFrame([
                {"Month": edit_month, "MonthDate": m_dt, "Branch": br, **{m: np.nan for m in metrics}}
                for br in filter_br_raw
            ])

        ed_ver = st.session_state.get(f"ed_ver_{edit_month}", 0)
        edited_df = st.data_editor(
            df_edit_src,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            disabled=["Month", "MonthDate"],
            key=f"editor_{edit_month}_{ed_ver}",
        )

        if st.button("💾 টেবিলের পরিবর্তন ডেটাবেসে সেভ করুন", type="primary", use_container_width=True):
            edited_df = edited_df.copy()
            edited_df["Month"] = edit_month
            edited_df["MonthDate"] = RANGE_LABEL_TO_DATE.get(edit_month, datetime(2027, 1, 1))
            cloud_ok, cloud_err = upsert_branch_rows(edited_df, metrics)
            st.session_state.pop("last_out_sig", None)
            st.session_state[f"ed_ver_{edit_month}"] = ed_ver + 1
            st.success(f"{edit_month} মাসের ডেটা সংরক্ষিত হয়েছে!")
            if supabase_enabled() and not cloud_ok:
                st.warning(f"লোকাল DB সেভ হয়েছে, কিন্তু ক্লাউড সিঙ্ক হয়নি: {cloud_err}")
            st.rerun()
    else:
        c_m, c_b = st.columns(2)
        m_mob = c_m.selectbox("মাস", options=dropdown_months, index=safe_index(dropdown_months, selected_month_kpi), key="mob_m")
        b_mob = c_b.selectbox("ব্রাঞ্চ", options=all_branches, key="mob_b")

        cur_row = df_branch[(df_branch["Month"] == m_mob) & (df_branch["Branch"] == b_mob)]
        base_vals = (
            cur_row.iloc[0].to_dict()
            if not cur_row.empty
            else {"Month": m_mob, "MonthDate": RANGE_LABEL_TO_DATE.get(m_mob, datetime(2027, 1, 1)), "Branch": b_mob}
        )

        with st.form(key=f"mob_form_{m_mob}_{b_mob}"):
            updated_vals = {}
            cols = st.columns(2)
            for idx, m in enumerate(metrics):
                v = to_float(base_vals.get(m, np.nan))
                was_missing = np.isnan(v)
                default_v = 0.0 if was_missing else float(v)
                step_v = 0.01 if m in PERCENT_METRICS else 1.0
                fmt_v = "%.2f" if m in PERCENT_METRICS else "%.0f"
                with cols[idx % 2]:
                    num_val = st.number_input(m, value=default_v, step=step_v, format=fmt_v)
                    if was_missing and num_val == 0.0:
                        keep_empty = st.checkbox(f"{m} ফাঁকা (None) রাখুন", value=True, key=f"empty_{m_mob}_{b_mob}_{m}")
                        updated_vals[m] = None if keep_empty else 0.0
                    else:
                        updated_vals[m] = num_val

            submitted = st.form_submit_button("💾 এই ব্রাঞ্চের ডেটা সেভ করুন", type="primary", use_container_width=True)
            if submitted:
                save_df = pd.DataFrame([{
                    "Month": m_mob,
                    "MonthDate": base_vals.get("MonthDate", RANGE_LABEL_TO_DATE.get(m_mob, datetime(2027, 1, 1))),
                    "Branch": b_mob,
                    **updated_vals,
                }])
                cloud_ok, cloud_err = upsert_branch_rows(save_df, metrics)
                st.session_state.pop("last_out_sig", None)
                st.success(f"{m_mob} — {b_mob} আপডেট হয়েছে!")
                if supabase_enabled() and not cloud_ok:
                    st.warning(f"লোকাল DB সেভ হয়েছে, কিন্তু ক্লাউড সিঙ্ক হয়নি: {cloud_err}")
                st.rerun()

    st.markdown("---")
    st.download_button(
        label="📥 সম্পূর্ণ ডেটা CSV হিসেবে ডাউনলোড করুন",
        data=df_branch.drop(columns=["MonthDate"]).to_csv(index=False).encode("utf-8-sig"),
        file_name="khulshi_jan26_dec29_data.csv",
        mime="text/csv",
    )
