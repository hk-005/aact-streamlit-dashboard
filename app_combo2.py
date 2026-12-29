import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from table_utils import render_dataframe

st.set_page_config(
    page_title="AACT Clinical Trials Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("Clinical Trials: Global Footprint & Sponsorship")
st.caption("Interactive dashboard built from AACT summary exports (Studies, Sponsors, Facilities, Countries)")

st.markdown(
    """
    **Project Objective:** Evaluate the global footprint, registration trends, and sponsorship structure
    of **616,324** clinical trials from the AACT database (*Studies, Sponsors, Facilities, Countries*)
    to understand who funds trials, which phases dominate, and where research sites are concentrated.
    """
)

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


def find_col(df: pd.DataFrame, candidates: list[str], fallback_idx: int = 0) -> str:
    lower_map = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return df.columns[fallback_idx]


def find_num_col(df: pd.DataFrame) -> str | None:
    nums = df.select_dtypes(include="number").columns.tolist()
    return nums[-1] if nums else None


def fmt_num(val) -> str:
    if isinstance(val, (int, float)):
        return f"{val:,}"
    return str(val)


# --- Load Data ---
kpis = load_kpis()
yearly = load_csv("yearly_starts.csv")
agency = load_csv("agency_summary.csv")
phase_agency = load_csv("phase_agency.csv")
countries = load_csv("countries_summary.csv")
cities = load_csv("top_cities.csv")
sponsors = load_csv("top_sponsors.csv")

# --- Sidebar Filters ---
st.sidebar.header("Dashboard Filters")
top_n = st.sidebar.slider("Top N items (Cities / Sponsors / Countries)", 5, 30, 15)
show_labels = st.sidebar.checkbox("Show data labels on charts", value=True)

if not yearly.empty and "year" in yearly.columns:
    yr_vals = pd.to_numeric(yearly["year"], errors="coerce").dropna().astype(int)
    if not yr_vals.empty:
        yr_min, yr_max = int(yr_vals.min()), int(yr_vals.max())
        year_range = st.sidebar.slider("Year Range", yr_min, yr_max, (max(yr_min, yr_max - 15), yr_max))
        yearly = yearly[yearly["year"].between(year_range[0], year_range[1])]

selected_agencies = []
if not phase_agency.empty:
    a_col_filter = find_col(phase_agency, ["agency_class", "agency"], 1)
    all_agencies = sorted(phase_agency[a_col_filter].dropna().astype(str).unique().tolist())
    selected_agencies = st.sidebar.multiselect("Agency Classes (Phase view)", all_agencies, default=all_agencies)

# --- KPI Rows (4 + 3 so full numbers never truncate) ---
if kpis:
    items = list(kpis.items())
    row1 = items[:4]
    row2 = items[4:]

    cols1 = st.columns(max(len(row1), 1))
    for col, (label, value) in zip(cols1, row1):
        col.metric(label.replace("_", " ").title(), fmt_num(value))

    if row2:
        cols2 = st.columns(4)
        for idx, (label, value) in enumerate(row2):
            cols2[idx].metric(label.replace("_", " ").title(), fmt_num(value))

st.divider()

# --- Tabs ---
tab_overview, tab_geo, tab_sponsors, tab_data = st.tabs(
    ["Overview & Trends", "Global Footprint", "Sponsors & Phases", "Data Explorer"]
)

# === TAB 1: OVERVIEW & TRENDS ===
with tab_overview:
    st.caption("Question 1: How has clinical trial registration grown over time, and which agency classes lead funding?")
    c1, c2 = st.columns((1.35, 1))

    with c1:
        st.subheader("Yearly Trial Starts")
        if not yearly.empty:
            val_col = find_num_col(yearly)
            y_col = find_col(yearly, ["year", "start_year"])
            if val_col:
                yr_df = yearly.sort_values(y_col).copy()
                yr_df["label"] = yr_df[val_col].apply(lambda v: f"{v/1000:.1f}k" if v >= 1000 else f"{v:,}")
                fig_yr = px.area(
                    yr_df,
                    x=y_col,
                    y=val_col,
                    markers=True,
                    text="label" if show_labels else None,
                    labels={y_col: "Year", val_col: "Trials"},
                    template="plotly_dark",
                )
                fig_yr.update_traces(textposition="top center", cliponaxis=False)
                fig_yr.update_xaxes(type="category")
                fig_yr.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=400)
                st.plotly_chart(fig_yr, use_container_width=True)
        else:
            st.info("yearly_starts.csv not found.")

    with c2:
        st.subheader("Trials by Agency Class")
        if not agency.empty:
            val_col = find_num_col(agency)
            cat_col = find_col(agency, ["agency_class", "agency"])
            if val_col:
                fig_ag = px.pie(
                    agency,
                    names=cat_col,
                    values=val_col,
                    hole=0.52,
                    template="plotly_dark",
                )
                fig_ag.update_traces(
                    textposition="outside",
                    textinfo="label+percent" if show_labels else "percent",
                )
                fig_ag.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=400, showlegend=False)
                st.plotly_chart(fig_ag, use_container_width=True)
        else:
            st.info("agency_summary.csv not found.")

# === TAB 2: GLOBAL FOOTPRINT ===
with tab_geo:
    st.caption("Question 2: Where are clinical trial facilities concentrated globally, and which countries/cities host the most sites?")
    st.subheader("Global Distribution of Clinical Trials")
    if not countries.empty:
        c_col = find_col(countries, ["country", "name"])
        val_col = find_num_col(countries)
        if val_col:
            fig_map = px.choropleth(
                countries,
                locations=c_col,
                locationmode="country names",
                color=val_col,
                color_continuous_scale="Tealgrn",
                labels={val_col: "Sites / Trials"},
                template="plotly_dark",
            )
            fig_map.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=420)
            st.plotly_chart(fig_map, use_container_width=True)

    g1, g2 = st.columns(2)
    with g1:
        st.subheader(f"Top {top_n} Countries")
        if not countries.empty:
            c_col = find_col(countries, ["country", "name"])
            val_col = find_num_col(countries)
            if val_col:
                top_c = countries.sort_values(val_col, ascending=False).head(top_n).sort_values(val_col, ascending=True).copy()
                top_c["label"] = top_c[val_col].apply(lambda v: f"{v:,}")
                fig_c = px.bar(
                    top_c,
                    x=val_col,
                    y=c_col,
                    orientation="h",
                    text="label" if show_labels else None,
                    color=val_col,
                    color_continuous_scale="Blues",
                    template="plotly_dark",
                )
                fig_c.update_traces(textposition="outside", cliponaxis=False)
                fig_c.update_layout(coloraxis_showscale=False, margin=dict(l=10, r=60, t=20, b=10), height=440)
                st.plotly_chart(fig_c, use_container_width=True)

    with g2:
        st.subheader(f"Top {top_n} Cities")
        if not cities.empty:
            city_col = find_col(cities, ["city", "name"])
            val_col = find_num_col(cities)
            if val_col:
                top_ct = cities.sort_values(val_col, ascending=False).head(top_n).sort_values(val_col, ascending=True).copy()
                top_ct["label"] = top_ct[val_col].apply(lambda v: f"{v:,}")
                fig_ct = px.bar(
                    top_ct,
                    x=val_col,
                    y=city_col,
                    orientation="h",
                    text="label" if show_labels else None,
                    color=val_col,
                    color_continuous_scale="Mint",
                    template="plotly_dark",
                )
                fig_ct.update_traces(textposition="outside", cliponaxis=False)
                fig_ct.update_layout(coloraxis_showscale=False, margin=dict(l=10, r=60, t=20, b=10), height=440)
                st.plotly_chart(fig_ct, use_container_width=True)

# === TAB 3: SPONSORS & PHASES ===
with tab_sponsors:
    st.caption("Question 3: How do trial phases differ by agency class, and who are the top sponsors?")
    st.subheader("Trial Phases by Agency Class")
    if not phase_agency.empty:
        p_col = find_col(phase_agency, ["phase"], 0)
        a_col = find_col(phase_agency, ["agency_class", "agency"], 1)
        val_col = find_num_col(phase_agency)
        if val_col:
            pa = phase_agency.copy()
            pa[p_col] = pa[p_col].fillna("Not Specified").replace({"None": "Not Specified", "": "Not Specified"})
            if selected_agencies:
                pa = pa[pa[a_col].astype(str).isin(selected_agencies)]
            pa = pa.groupby([p_col, a_col], as_index=False)[val_col].sum()
            phase_totals = pa.groupby(p_col, as_index=False)[val_col].sum()
            phase_totals["total_label"] = phase_totals[val_col].apply(lambda v: f"{v:,}")

            fig_pa = px.bar(
                pa,
                x=p_col,
                y=val_col,
                color=a_col,
                barmode="stack",
                template="plotly_dark",
                labels={p_col: "Phase", val_col: "Trials", a_col: "Agency Class"},
            )
            if show_labels:
                fig_pa.add_scatter(
                    x=phase_totals[p_col],
                    y=phase_totals[val_col],
                    mode="text",
                    text=phase_totals["total_label"],
                    textposition="top center",
                    showlegend=False,
                )
            fig_pa.update_layout(margin=dict(l=10, r=10, t=35, b=10), height=420)
            st.plotly_chart(fig_pa, use_container_width=True)

    st.subheader(f"Top {top_n} Sponsors")
    if not sponsors.empty:
        s_col = find_col(sponsors, ["name", "sponsor"])
        val_col = find_num_col(sponsors)
        if val_col:
            top_s = sponsors.sort_values(val_col, ascending=False).head(top_n).copy()
            top_s["label"] = top_s[val_col].apply(lambda v: f"{v:,}")
            fig_tree = px.treemap(
                top_s,
                path=[s_col],
                values=val_col,
                color=val_col,
                color_continuous_scale="Teal",
                template="plotly_dark",
            )
            fig_tree.update_traces(
                textinfo="label+value" if show_labels else "label",
                texttemplate="%{label}<br>%{value:,}" if show_labels else "%{label}",
            )
            fig_tree.update_layout(margin=dict(l=10, r=10, t=20, b=10), height=440)
            st.plotly_chart(fig_tree, use_container_width=True)

# === TAB 4: DATA EXPLORER ===
with tab_data:
    st.caption("Question 4: Underlying aggregated summary tables exported from PostgreSQL for full transparency.")
    st.subheader("Raw Summary Tables")
    tables = {
        "Yearly Starts": yearly,
        "Agency Summary": agency,
        "Phase by Agency": phase_agency,
        "Countries Summary": countries,
        "Top Cities": cities,
        "Top Sponsors": sponsors,
    }
    filenames = {
        "Yearly Starts": "yearly_starts.csv",
        "Agency Summary": "agency_summary.csv",
        "Phase by Agency": "phase_agency.csv",
        "Countries Summary": "countries_summary.csv",
        "Top Cities": "top_cities.csv",
        "Top Sponsors": "top_sponsors.csv",
    }
    choice = st.selectbox("Select table to inspect", list(tables.keys()))
    selected_df = tables[choice]
    render_dataframe(selected_df, key=f"explorer_{choice}", height=450)
    if not selected_df.empty:
        st.download_button(
            label=f"Download {filenames[choice]}",
            data=selected_df.to_csv(index=False).encode("utf-8"),
            file_name=filenames[choice],
            mime="text/csv",
        )

# --- Key Findings ---
st.divider()
st.subheader("Key Findings")
st.markdown(
    """
    - **Scale of Research:** The dataset spans **616,324** registered studies across **226** countries and **3,581,411** research sites, supported by **104,192** unique sponsors.
    - **Trial Status & Size:** **338,225** trials are marked completed and **65,304** are actively recruiting, with a typical (median) enrollment of **72** participants per study.
    - **Sponsorship & Phase Mix:** Use the *Overview & Trends* and *Sponsors & Phases* tabs to compare how *OTHER* (academic/non-profit) and *INDUSTRY* sponsors distribute volume across clinical phases.
    - **Geographic Footprint:** The *Global Footprint* tab highlights which countries and cities concentrate the largest share of trial sites worldwide.
    """
)
