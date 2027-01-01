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
    url, key = get_supabase_
