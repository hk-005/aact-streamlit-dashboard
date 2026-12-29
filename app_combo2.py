import json
from pathlib import Path
import pandas as pd
import streamlit as st
from table_utils import render_dataframe
st.set_page_config(page_title="AACT Combination 2 Dashboard", layout="wide")
st.title("Clinical Trials: Global Footprint & Sponsorship")

DATA_DIR = Path(__file__).parent / "data_summary"

@st.cache_data
def load_kpis() -> dict:
    kpi_path = DATA_DIR / "kpis.json"
    if not kpi_path.exists():
        return {}
    return json.loads(kpi_path.read_text(encoding="utf-8"))

@st.cache_data
def load_csv(filename: str) -> pd.DataFrame:
    path = DATA_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)

kpis = load_kpis()
if kpis:
    cols = st.columns(len(kpis))
    for col, (label, value) in zip(cols, kpis.items()):
        col.metric(label.replace("_", " ").title(), f"{value:,}" if isinstance(value, (int, float)) else value)

datasets = {
    "Yearly Starts": "yearly_starts.csv",
    "Agency Summary": "agency_summary.csv",
    "Phase by Agency": "phase_agency.csv",
    "Countries Summary": "countries_summary.csv",
    "Top Cities": "top_cities.csv",
    "Top Sponsors": "top_sponsors.csv",
}

for title, filename in datasets.items():
    df = load_csv(filename)
    st.subheader(title)
    if df.empty:
        st.info(f"{filename} not found or empty.")
        continue
    render_dataframe(df, key=f"tbl_{filename}")
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if len(df.columns) >= 2 and numeric_cols:
        idx_col = df.columns[0]
        val_col = numeric_cols[-1]
        st.bar_chart(df.set_index(idx_col)[val_col].head(20))
