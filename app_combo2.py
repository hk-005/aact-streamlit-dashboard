import re
import json
from pathlib import Path
import numpy as np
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

AGENCY_LABELS = {
    "OTHER": "Academic / Hospitals / NGOs",
    "INDUSTRY": "Industry",
    "OTHER_GOV": "Government",
    "NIH": "NIH",
    "NETWORK": "Network",
    "FED": "Federal Agency",
    "INDIV": "Individual",
    "UNKNOWN": "Unknown",
    "AMBIG": "Ambiguous",
}

PHASE_LABELS = {
    "NONE": "Observational / Unphased",
    "NOT SPECIFIED": "Observational / Unphased",
    "NA": "Observational / Unphased",
    "N/A": "Observational / Unphased",
    "EARLY_PHASE1": "Early Phase 1",
    "PHASE1": "Phase 1",
    "PHASE1/PHASE2": "Phase 1 / 2",
    "PHASE2": "Phase 2",
    "PHASE2/PHASE3": "Phase 2 / 3",
    "PHASE3": "Phase 3",
    "PHASE4": "Phase 4",
}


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


HIDDEN_AGENCIES = {"UNKNOWN", "AMBIG"}

def filter_known_agencies(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df[~df[col].astype(str).str.strip().str.upper().isin(HIDDEN_AGENCIES)].copy()

def clean_agency_label(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper().map(AGENCY_LABELS).fillna(series.astype(str))


def clean_phase_label(series: pd.Series) -> pd.Series:
    cleaned = series.fillna("Observational / Unphased").astype(str).str.strip()
    upper = cleaned.str.upper()
    mask_empty = upper.isin({"", "NONE", "NULL", "NAN"})
    mapped = upper.map(PHASE_LABELS).fillna(cleaned)
    return mapped.where(~mask_empty, "Observational / Unphased")


# --- Load Data ---
kpis = load_kpis()
yearly = load_csv("yearly_starts.csv")
agency = load_csv("agency_summary.csv")
phase_agency = load_csv("phase_agency.csv")
countries = load_csv("countries_summary.csv")
cities = load_csv("top_cities.csv")
sponsors = load_csv("top_sponsors.csv")
cities_by_country = load_csv("data_summary/cities_by_country.csv")
sponsors_by_country = load_csv("data_summary/sponsors_by_country.csv")
yearly_by_country = load_csv("data_summary/yearly_by_country.csv")
cities_by_country = load_csv("data_summary/cities_by_country.csv")
sponsors_by_country = load_csv("data_summary/sponsors_by_country.csv")

# --- Sidebar Filters ---
st.sidebar.header("Dashboard Filters")
top_n = st.sidebar.slider("Top N items (Cities / Sponsors / Countries)", 5, 30, 10)
include_other = st.sidebar.checkbox("Include Academic / Hospitals / NGOs", value=True)
include_unspecified_phase = st.sidebar.checkbox("Include Observational / Unphased", value=True)

if not yearly.empty and "year" in yearly.columns:
    yr_vals = pd.to_numeric(yearly["year"], errors="coerce").dropna().astype(int)
    if not yr_vals.empty:
        yr_min, yr_max = int(yr_vals.min()), int(yr_vals.max())
        year_range = st.sidebar.slider("Year Range", yr_min, yr_max, (max(yr_min, yr_max - 15), yr_max))
        yearly = yearly[yearly["year"].between(year_range[0], year_range[1])]

# --- KPI Rows (4 + 3 so full numbers never truncate) ---
if kpis:
    items = list(kpis.items())
    row1 = items[:4]
    row2 = items[4:]

    cols1 = st.columns(max(len(row1), 1))
    for col, (label, value) in zip(cols1, row1):
        col.metric(("Study-Site Participations" if label == "total_sites" else label.replace("_", " ").title()), fmt_num(value))

    if row2:
        cols2 = st.columns(4)
        for idx, (label, value) in enumerate(row2):
            cols2[idx].metric(("Study-Site Participations" if label == "total_sites" else label.replace("_", " ").title()), fmt_num(value))

st.divider()

# --- Tabs ---
tab_overview, tab_geo, tab_sponsors, tab_summary = st.tabs(["Overview & Trends", "Global Footprint", "Sponsors & Phases", "Country Profile"])

# === TAB 1: OVERVIEW & TRENDS ===
with tab_overview:
    c1, c2 = st.columns((1.35, 1))

    with c1:
        st.subheader("Yearly Trial Starts")
        if not yearly.empty:
            val_col = find_num_col(yearly)
            y_col = find_col(yearly, ["year", "start_year"])
            if val_col:
                yr_df = yearly.sort_values(y_col).copy()
                fig_yr = px.area(
                    yr_df,
                    x=y_col,
                    y=val_col,
                    markers=True,
                    labels={y_col: "Year", val_col: "Trials"},
                    template="plotly_dark",
                )
                fig_yr.update_traces(
                    hovertemplate="<b>Year:</b> %{x}<br><b>Trials:</b> %{y:,}<extra></extra>"
                )
                fig_yr.update_xaxes(type="category")
                fig_yr.update_layout(margin=dict(l=10, r=10, t=25, b=10), height=390)
                st.plotly_chart(fig_yr, width="stretch")
        else:
            st.info("yearly_starts.csv not found.")

    with c2:
        st.subheader("Trials by Agency Class")
        if not agency.empty:
            val_col = find_num_col(agency)
            cat_col = find_col(agency, ["agency_class", "agency"])
            ag_df = filter_known_agencies(agency, cat_col)
            if not include_other:
                ag_df = ag_df[ag_df[cat_col].astype(str).str.strip().str.upper() != "OTHER"]
            ag_df[cat_col] = clean_agency_label(ag_df[cat_col])
            if val_col and not ag_df.empty:
                fig_ag = px.pie(
                    ag_df,
                    names=cat_col,
                    values=val_col,
                    hole=0.55,
                    template="plotly_dark",
                )
                fig_ag.update_traces(
                    textinfo="none",
                    hovertemplate="<b>%{label}</b><br>Trials: %{value:,}<br>Share: %{percent}<extra></extra>",
                )
                fig_ag.update_layout(
                    margin=dict(l=10, r=10, t=25, b=10),
                    height=390,
                    legend=dict(orientation="v", yanchor="middle", y=0.5),
                )
                st.plotly_chart(fig_ag, width="stretch")

    st.subheader("Year-over-Year Growth (%)")
    if not yearly.empty:
        val_col = find_num_col(yearly)
        y_col = find_col(yearly, ["year", "start_year"])
        if val_col:
            yoy_df = yearly.sort_values(y_col).copy()
            yoy_df["yoy_pct"] = yoy_df[val_col].pct_change() * 100
            yoy_df = yoy_df.dropna(subset=["yoy_pct"])
            fig_yoy = px.bar(
                yoy_df,
                x=y_col,
                y="yoy_pct",
                color="yoy_pct",
                color_continuous_scale="RdYlGn",
                labels={y_col: "Year", "yoy_pct": "YoY Change (%)"},
                template="plotly_dark",
            )
            fig_yoy.update_traces(
                hovertemplate="<b>Year:</b> %{x}<br><b>YoY Growth:</b> %{y:.1f}%<extra></extra>"
            )
            fig_yoy.update_xaxes(type="category")
            fig_yoy.update_layout(coloraxis_showscale=False, margin=dict(l=10, r=10, t=20, b=10), height=300)
            st.plotly_chart(fig_yoy, width="stretch")

    st.subheader("Key Findings: Overview & Trends")
    if not yearly.empty and find_num_col(yearly):
        y_col = find_col(yearly, ["year", "start_year"])
        v_col = find_num_col(yearly)
        yr_sorted = yearly.sort_values(y_col)
        peak_row = yr_sorted.loc[yr_sorted[v_col].idxmax()]
        low_row = yr_sorted.loc[yr_sorted[v_col].idxmin()]
        start_row = yr_sorted.iloc[0]
        end_row = yr_sorted.iloc[-1]
        avg_per_yr = yr_sorted[v_col].mean()
        total_range = yr_sorted[v_col].sum()
        growth_pct = ((end_row[v_col] - start_row[v_col]) / start_row[v_col] * 100) if start_row[v_col] else 0

        f1, f2 = st.columns(2)
        with f1:
            st.markdown(
                f"""
                - **Selected Period Volume:** **{int(total_range):,}** trials started between **{int(start_row[y_col])}** and **{int(end_row[y_col])}** (averaging **{avg_per_yr:,.0f}** per year).
                - **Overall Growth:** Annual starts changed from **{int(start_row[v_col]):,}** in **{int(start_row[y_col])}** to **{int(end_row[v_col]):,}** in **{int(end_row[y_col])}** (**{growth_pct:+,.1f}%**).
                """
            )
        with f2:
            st.markdown(
                f"""
                - **Peak vs. Lowest Year:** Peak was **{int(peak_row[y_col])}** (**{int(peak_row[v_col]):,}** trials); lowest in range was **{int(low_row[y_col])}** (**{int(low_row[v_col]):,}** trials).
                """
            )
    if not agency.empty and find_num_col(agency):
        cat_col = find_col(agency, ["agency_class", "agency"])
        v_col = find_num_col(agency)
        ag_clean = filter_known_agencies(agency, cat_col)
        ag_clean[cat_col] = clean_agency_label(ag_clean[cat_col])
        ag_sorted = ag_clean.sort_values(v_col, ascending=False)
        total_ag = ag_sorted[v_col].sum()
        if len(ag_sorted) >= 2:
            top1 = ag_sorted.iloc[0]
            top2 = ag_sorted.iloc[1]
            st.markdown(
                f"- **Top Two Funding Classes:** **{top1[cat_col]}** (**{int(top1[v_col]):,}**, {top1[v_col]/total_ag*100:.1f}%) and **{top2[cat_col]}** (**{int(top2[v_col]):,}**, {top2[v_col]/total_ag*100:.1f}%) together drive **{(top1[v_col]+top2[v_col])/total_ag*100:.1f}%** of all trials."
            )
# === TAB 2: GLOBAL FOOTPRINT ===
with tab_geo:
    st.subheader("Global Distribution (Country Studies)")
    if not countries.empty:
        c_col = find_col(countries, ["country", "name"])
        val_col = find_num_col(countries)
        if val_col:
            map_df = countries.copy()
            total_c_map = countries[val_col].sum()
            map_df["share_pct"] = (map_df[val_col] / total_c_map * 100) if total_c_map else 0
            map_df["log_scale"] = np.log10(map_df[val_col].clip(lower=1))
            fig_map = px.choropleth(
                map_df,
                locations=c_col,
                locationmode="country names",
                color="log_scale",
                custom_data=[val_col, "share_pct"],
                color_continuous_scale="Turbo",
                template="plotly_dark",
            )
            fig_map.update_traces(
                marker_line_color="rgba(255,255,255,0.22)",
                marker_line_width=0.5,
                hovertemplate="<b>%{location}</b><br>Studies: %{customdata[0]:,}<br>Share: %{customdata[1]:.2f}%<extra></extra>",
            )
            fig_map.update_geos(
                projection_type="natural earth",
                showcoastlines=True,
                coastlinecolor="rgba(255,255,255,0.25)",
                showland=True,
                landcolor="#1e222a",
                showocean=True,
                oceancolor="#0e1117",
                showframe=False,
                bgcolor="#0e1117",
            )
            fig_map.update_coloraxes(
                colorbar=dict(
                    title="Studies (log scale)",
                    tickvals=[1, 2, 3, 4, 5],
                    ticktext=["10", "100", "1K", "10K", "100K"],
                )
            )
            fig_map.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=450)
            st.plotly_chart(fig_map, width="stretch")

    g1, g2 = st.columns(2)
    with g1:
        st.subheader(f"Top {top_n} Countries (by Studies)")
        if not countries.empty:
            c_col = find_col(countries, ["country", "name"])
            val_col = find_num_col(countries)
            if val_col:
                total_c_bar = countries[val_col].sum()
                top_c = countries.sort_values(val_col, ascending=False).head(top_n).sort_values(val_col, ascending=True).copy()
                top_c["share_pct"] = (top_c[val_col] / total_c_bar * 100) if total_c_bar else 0
                fig_c = px.bar(
                    top_c,
                    x=val_col,
                    y=c_col,
                    orientation="h",
                    color=val_col,
                    color_continuous_scale="Blues",
                    custom_data=["share_pct"],
                    labels={val_col: "Studies", c_col: "Country"},
                    template="plotly_dark",
                )
                fig_c.update_traces(
                    hovertemplate="<b>%{y}</b><br>Studies: %{x:,}<br>Share: %{customdata[0]:.2f}%<extra></extra>"
                )
                fig_c.update_layout(coloraxis_showscale=False, margin=dict(l=10, r=20, t=20, b=10), height=420)
                st.plotly_chart(fig_c, width="stretch")

    with g2:
        st.subheader(f"Top {top_n} Cities (by Study-Site Participations)")
        if not cities.empty:
            city_col = find_col(cities, ["city", "name"])
            val_col = find_num_col(cities)
            if val_col:
                total_ct_bar = cities[val_col].sum()
                top_ct = cities.sort_values(val_col, ascending=False).head(top_n).sort_values(val_col, ascending=True).copy()
                top_ct["share_pct"] = (top_ct[val_col] / total_ct_bar * 100) if total_ct_bar else 0
                fig_ct = px.bar(
                    top_ct,
                    x=val_col,
                    y=city_col,
                    orientation="h",
                    color=val_col,
                    color_continuous_scale="Mint",
                    custom_data=["share_pct"],
                    labels={val_col: "Study-Site Participations", city_col: "City"},
                    template="plotly_dark",
                )
                fig_ct.update_traces(
                    hovertemplate="<b>%{y}</b><br>Study-Site Participations: %{x:,}<br>Share: %{customdata[0]:.2f}%<extra></extra>"
                )
                fig_ct.update_layout(coloraxis_showscale=False, margin=dict(l=10, r=20, t=20, b=10), height=420)
                st.plotly_chart(fig_ct, width="stretch")

    st.subheader(f"Study Concentration: Top {top_n} Countries vs. Rest of World")
    if not countries.empty:
        c_col = find_col(countries, ["country", "name"])
        val_col = find_num_col(countries)
        if val_col:
            c_sorted_all = countries.sort_values(val_col, ascending=False)
            top_sum = c_sorted_all.head(top_n)[val_col].sum()
            rest_count = max(len(c_sorted_all) - top_n, 0)
            rest_sum = c_sorted_all.iloc[top_n:][val_col].sum()
            conc_df = pd.DataFrame(
                {
                    "Group": [f"Top {top_n} Countries", f"Remaining {rest_count} Countries"],
                    "Studies": [top_sum, rest_sum],
                }
            )
            fig_conc = px.pie(
                conc_df,
                names="Group",
                values="Studies",
                hole=0.55,
                color="Group",
                color_discrete_map={
                    f"Top {top_n} Countries": "#3b82f6",
                    f"Remaining {rest_count} Countries": "#334155",
                },
                template="plotly_dark",
            )
            fig_conc.update_traces(
                textinfo="none",
                hovertemplate="<b>%{label}</b><br>Studies: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
            fig_conc.update_layout(margin=dict(l=10, r=10, t=20, b=10), height=320)
            st.plotly_chart(fig_conc, width="stretch")

    st.subheader("Key Findings: Global Footprint")
    geo_left, geo_right = st.columns(2)
    with geo_left:
        if not countries.empty and find_num_col(countries):
            c_col = find_col(countries, ["country", "name"])
            v_col = find_num_col(countries)
            c_sorted = countries.sort_values(v_col, ascending=False)
            total_c = c_sorted[v_col].sum()
            top1 = c_sorted.iloc[0]
            top_n_sum = c_sorted.head(top_n)[v_col].sum()
            top_n_pct = (top_n_sum / total_c * 100) if total_c else 0
            st.markdown(
                f"""
                - **Leading Country:** **{top1[c_col]}** ranks #1 with **{int(top1[v_col]):,}** studies (**{top1[v_col]/total_c*100:.1f}%** of country-level studies).
                - **Top {top_n} Concentration:** The top **{top_n}** countries account for **{top_n_sum:,}** studies (**{top_n_pct:.1f}%**), while the remaining **{max(len(c_sorted)-top_n, 0)}** countries hold **{100-top_n_pct:.1f}%**.
                """
            )
    with geo_right:
        if not cities.empty and find_num_col(cities):
            city_col = find_col(cities, ["city", "name"])
            v_col = find_num_col(cities)
            ct_sorted = cities.sort_values(v_col, ascending=False)
            top_ct = ct_sorted.iloc[0]
            runner_ct = ct_sorted.iloc[1] if len(ct_sorted) > 1 else None
            extra_city = (
                f" ahead of **{runner_ct[city_col]}** (**{int(runner_ct[v_col]):,}** sites)"
                if runner_ct is not None
                else ""
            )
            st.markdown(
                f"""
                - **Leading Research City:** **{top_ct[city_col]}** hosts **{int(top_ct[v_col]):,}** trial sites{extra_city}.
                - **Global Footprint:** Studies span **{len(countries):,}** countries, with secondary hubs clearly visible on the log-scaled world map.
                """
            )
# === TAB 3: SPONSORS & PHASES ===
with tab_sponsors:
    p_col_tab, n_col_tab = st.columns(2)
    with p_col_tab:
        st.subheader("Trial Phases by Agency Class (Counts)")
        if not phase_agency.empty:
            p_col = find_col(phase_agency, ["phase"], 0)
            a_col = find_col(phase_agency, ["agency_class", "agency"], 1)
            val_col = find_num_col(phase_agency)
            if val_col:
                pa = phase_agency.copy()
                pa = filter_known_agencies(pa, a_col)
                if not include_other:
                    pa = pa[pa[a_col].astype(str).str.strip().str.upper() != "OTHER"]
                pa[p_col] = clean_phase_label(pa[p_col])
                pa[a_col] = clean_agency_label(pa[a_col])
                if not include_unspecified_phase:
                    pa = pa[pa[p_col] != "Observational / Unphased"]
                pa = pa[~pa[a_col].astype(str).isin(["Unknown", "Ambiguous"])].groupby([p_col, a_col], as_index=False)[val_col].sum()
                fig_pa = px.bar(
                    pa,
                    x=p_col,
                    y=val_col,
                    color=a_col,
                    barmode="stack",
                    template="plotly_dark",
                    labels={p_col: "Phase", val_col: "Trials", a_col: "Agency Class"},
                )
                fig_pa.update_traces(
                    hovertemplate="<b>Phase:</b> %{x}<br><b>Agency:</b> %{fullData.name}<br><b>Trials:</b> %{y:,}<extra></extra>"
                )
                fig_pa.update_layout(margin=dict(l=10, r=10, t=25, b=10), height=400)
                st.plotly_chart(fig_pa, width="stretch")

    with n_col_tab:
        st.subheader("Phase Mix Within Each Agency (100% Normalized)")
        if not phase_agency.empty:
            p_col = find_col(phase_agency, ["phase"], 0)
            a_col = find_col(phase_agency, ["agency_class", "agency"], 1)
            val_col = find_num_col(phase_agency)
            if val_col:
                pa_norm = phase_agency.copy()
                pa_norm = filter_known_agencies(pa_norm, a_col)
                if not include_other:
                    pa_norm = pa_norm[pa_norm[a_col].astype(str).str.strip().str.upper() != "OTHER"]
                pa_norm[p_col] = clean_phase_label(pa_norm[p_col])
                pa_norm[a_col] = clean_agency_label(pa_norm[a_col])
                if not include_unspecified_phase:
                    pa_norm = pa_norm[pa_norm[p_col] != "Observational / Unphased"]
                pa_norm = pa_norm[~pa_norm[a_col].astype(str).isin(["Unknown", "Ambiguous"])].groupby([a_col, p_col], as_index=False)[val_col].sum()
                totals = pa_norm.groupby(a_col)[val_col].transform("sum")
                pa_norm["share_pct"] = np.where(totals > 0, pa_norm[val_col] / totals * 100, 0)
                fig_norm = px.bar(
                    pa_norm,
                    x=a_col,
                    y="share_pct",
                    color=p_col,
                    barmode="stack",
                    template="plotly_dark",
                    labels={a_col: "Agency Class", "share_pct": "Share (%)", p_col: "Phase"},
                )
                fig_norm.update_traces(
                    hovertemplate="<b>Agency:</b> %{x}<br><b>Phase:</b> %{fullData.name}<br><b>Share:</b> %{y:.1f}%<extra></extra>"
                )
                fig_norm.update_layout(margin=dict(l=10, r=10, t=25, b=10), height=400)
                st.plotly_chart(fig_norm, width="stretch")

    st.subheader(f"Top {top_n} Sponsors")
    if not sponsors.empty:
        s_col = find_col(sponsors, ["name", "sponsor"])
        val_col = find_num_col(sponsors)
        if val_col:
            total_s = sponsors[val_col].sum()
            top_s = sponsors.sort_values(val_col, ascending=False).head(top_n).copy()
            top_s["share_pct"] = (top_s[val_col] / total_s * 100) if total_s else 0
            fig_tree = px.treemap(
                top_s,
                path=[s_col],
                values=val_col,
                color=val_col,
                color_continuous_scale="Teal",
                template="plotly_dark",
            )
            fig_tree.update_traces(
                textinfo="label",
                customdata=top_s[["share_pct"]],
                hovertemplate="<b>%{label}</b><br>Trials: %{value:,}<br>Share: %{customdata[0]:.2f}%<extra></extra>",
            )
            fig_tree.update_layout(margin=dict(l=10, r=10, t=20, b=10), height=420)
            st.plotly_chart(fig_tree, width="stretch")

    st.subheader("Key Findings: Sponsors & Phases")
    sp_left, sp_right = st.columns(2)
    with sp_left:
        if not phase_agency.empty and find_num_col(phase_agency):
            p_col = find_col(phase_agency, ["phase"], 0)
            a_col = find_col(phase_agency, ["agency_class", "agency"], 1)
            val_col = find_num_col(phase_agency)
            pa_clean = filter_known_agencies(phase_agency, a_col)
            if not include_other:
                pa_clean = pa_clean[pa_clean[a_col].astype(str).str.strip().str.upper() != "OTHER"]
            pa_clean[p_col] = clean_phase_label(pa_clean[p_col])
            if not include_unspecified_phase:
                pa_clean = pa_clean[pa_clean[p_col] != "Observational / Unphased"]
            phase_totals = pa_clean.groupby(p_col, as_index=False)[val_col].sum().sort_values(val_col, ascending=False)
            if not phase_totals.empty:
                tot_p = phase_totals[val_col].sum()
                top_p = phase_totals.iloc[0]
                sec_p = phase_totals.iloc[1] if len(phase_totals) > 1 else None
                sec_txt = (
                    f" followed by **{sec_p[p_col]}** (**{int(sec_p[val_col]):,}**, {sec_p[val_col]/tot_p*100:.1f}%)"
                    if sec_p is not None
                    else ""
                )
                st.markdown(
                    f"""
                    - **Dominant Phase (Current Filter):** **{top_p[p_col]}** leads with **{int(top_p[val_col]):,}** entries (**{top_p[val_col]/tot_p*100:.1f}%**){sec_txt}.
                    - **Filtered Phase Total:** **{int(tot_p):,}** total phase-tagged entries are currently displayed across the selected toggles.
                    """
                )
    with sp_right:
        if not sponsors.empty and find_num_col(sponsors):
            s_col = find_col(sponsors, ["name", "sponsor"])
            v_col = find_num_col(sponsors)
            s_sorted = sponsors.sort_values(v_col, ascending=False)
            top_s1 = s_sorted.iloc[0]
            top_n_s = s_sorted.head(top_n)[v_col].sum()
            avg_s = s_sorted.head(top_n)[v_col].mean()
            st.markdown(
                f"""
                - **Top Sponsor:** **{top_s1[s_col]}** leads with **{int(top_s1[v_col]):,}** trials.
                - **Top {top_n} Sponsors Volume:** Together they run **{int(top_n_s):,}** trials (averaging **{avg_s:,.0f}** trials per sponsor).
                """
            )
# === TAB 4: COUNTRY PROFILE ===
with tab_summary:
    import os
    def _load_country_csv(rel_path):
        for p in [rel_path, os.path.join(os.path.dirname(__file__), rel_path)]:
            if os.path.exists(p) and os.path.getsize(p) > 0:
                return pd.read_csv(p)
        return pd.DataFrame()

    cities_by_country = _load_country_csv("data_summary/cities_by_country.csv")
    sponsors_by_country = _load_country_csv("data_summary/sponsors_by_country.csv")
    yearly_by_country = _load_country_csv("data_summary/yearly_by_country.csv")
    st.subheader("Country Deep Dive & Comparison")
    st.caption("Explore a complete profile for any country—year-wise trend, top cities, and leading sponsors with share %—or compare two countries side by side.")

    # --- 1. Full Single-Country Profile ---
    if not countries.empty and find_num_col(countries):
        c_col = find_col(countries, ["country", "name"])
        v_col = find_num_col(countries)
        c_ranked = countries.sort_values(v_col, ascending=False).reset_index(drop=True)
        c_ranked["rank"] = c_ranked.index + 1
        tot_global = c_ranked[v_col].sum()
        c_ranked["share_pct"] = (c_ranked[v_col] / tot_global * 100) if tot_global else 0
        all_countries = c_ranked[c_col].tolist()

        default_idx = all_countries.index("India") if "India" in all_countries else 0
        selected_country = st.selectbox(
            "Select or type a country for full summary",
            all_countries,
            index=default_idx,
            key="profile_country",
        )

        row_c = c_ranked[c_ranked[c_col] == selected_country].iloc[0]
        c_studies = int(row_c[v_col])
        c_rank = int(row_c["rank"])
        c_share = float(row_c["share_pct"])

        # KPI Row
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Global Rank", f"#{c_rank}")
        p2.metric("Distinct Studies", f"{c_studies:,}")
        p3.metric("Global Share", f"{c_share:.2f}%")

        c_cities = pd.DataFrame()
        if not cities_by_country.empty:
            c_cities = cities_by_country[
                cities_by_country["country"].astype(str).str.lower() == selected_country.lower()
            ].sort_values("sites", ascending=False).reset_index(drop=True)
        p4.metric("Top Cities Shown", f"{min(top_n, len(c_cities))}")

        # Year-Wise Trend Chart for Selected Country
        if not yearly_by_country.empty:
            c_yr = yearly_by_country[
                yearly_by_country["country"].astype(str).str.lower() == selected_country.lower()
            ].sort_values("year")
            if not c_yr.empty:
                chart_col1, chart_col2 = st.columns([3, 2])
                with chart_col1:
                    st.markdown(f"**Year-Wise Trial Registrations: {selected_country}**")
                with chart_col2:
                    chart_mode = st.radio(
                        "View",
                        ["Bar + Trend", "Year-over-Year Growth (%)"],
                        horizontal=True,
                        label_visibility="collapsed",
                        key="country_yr_mode",
                    )

                if chart_mode == "Bar + Trend":
                    import plotly.graph_objects as go
                    fig_yr = go.Figure()
                    fig_yr.add_bar(
                        x=c_yr["year"],
                        y=c_yr["studies"],
                        name="Studies",
                        marker_color="#3b82f6",
                        opacity=0.85,
                        hovertemplate="<b>%{x}</b><br>Studies: %{y:,}<extra></extra>",
                    )
                    fig_yr.add_scatter(
                        x=c_yr["year"],
                        y=c_yr["studies"],
                        mode="lines+markers",
                        name="Trend",
                        line=dict(color="#f59e0b", width=2.5),
                        marker=dict(size=6, color="#f59e0b"),
                        hoverinfo="skip",
                    )
                    fig_yr.update_layout(
                        template="plotly_dark",
                        height=310,
                        margin=dict(l=40, r=20, t=20, b=20),
                        showlegend=False,
                        xaxis=dict(title="Year", dtick=1, automargin=True),
                        yaxis=dict(title="Studies", automargin=True),
                    )
                else:
                    c_yr = c_yr.copy()
                    c_yr["yoy_pct"] = c_yr["studies"].pct_change() * 100
                    c_yr_yoy = c_yr.dropna(subset=["yoy_pct"])
                    colors = ["#10b981" if v >= 0 else "#ef4444" for v in c_yr_yoy["yoy_pct"]]
                    import plotly.graph_objects as go
                    fig_yr = go.Figure(
                        go.Bar(
                            x=c_yr_yoy["year"],
                            y=c_yr_yoy["yoy_pct"],
                            marker_color=colors,
                            text=c_yr_yoy["yoy_pct"].map(lambda v: f"{v:+.1f}%"),
                            textposition="outside",
                            cliponaxis=False,
                            hovertemplate="<b>%{x}</b><br>Growth: %{y:+.1f}%<extra></extra>",
                        )
                    )
                    fig_yr.update_layout(
                        template="plotly_dark",
                        height=310,
                        margin=dict(l=40, r=20, t=30, b=20),
                        xaxis=dict(title="Year", dtick=1, automargin=True),
                        yaxis=dict(title="Growth (%)", zeroline=True, zerolinecolor="#64748b", automargin=True),
                    )

                st.plotly_chart(fig_yr, width="stretch")

        # Top Cities & Top Sponsors with Share %
        left_col, right_col = st.columns(2)
        with left_col:
            st.markdown(f"**Top Cities in {selected_country} (Study-Site Participations)**")
            if not c_cities.empty:
                tot_city_sites = c_cities["sites"].sum()
                c_cities["Rank"] = c_cities.index + 1
                c_cities["Share %"] = (c_cities["sites"] / tot_city_sites * 100).round(2) if tot_city_sites else 0
                st.dataframe(
                    c_cities[["Rank", "city", "sites", "Share %"]].head(top_n),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("No city records available for this country.")

        with right_col:
            st.markdown(f"**Top Lead Sponsors in {selected_country} (Trials)**")
            if not sponsors_by_country.empty:
                c_spon = sponsors_by_country[
                    sponsors_by_country["country"].astype(str).str.lower() == selected_country.lower()
                ].sort_values("trials", ascending=False).reset_index(drop=True)
                if not c_spon.empty:
                    tot_sp = c_spon["trials"].sum()
                    c_spon["Rank"] = c_spon.index + 1
                    c_spon["Share %"] = (c_spon["trials"] / tot_sp * 100).round(2) if tot_sp else 0
                    st.dataframe(
                        c_spon[["Rank", "sponsor", "trials", "Share %"]].head(top_n),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.caption("No sponsor records available for this country.")

        st.divider()

        # --- 2. Head-to-Head Country Comparator ---
        st.subheader("Head-to-Head Country Comparison")
        col_a, col_b = st.columns(2)
        with col_a:
            c1 = st.selectbox("Country A", all_countries, index=0, key="cmp_c1")
        with col_b:
            default_b = all_countries.index("India") if "India" in all_countries else (1 if len(all_countries) > 1 else 0)
            c2 = st.selectbox("Country B", all_countries, index=default_b, key="cmp_c2")

        r1 = c_ranked[c_ranked[c_col] == c1].iloc[0]
        r2 = c_ranked[c_ranked[c_col] == c2].iloc[0]

        m1, m2, m3 = st.columns(3)
        m1.metric(f"{c1} (Rank #{int(r1['rank'])})", f"{int(r1[v_col]):,}", f"{r1['share_pct']:.2f}% share")
        m2.metric(f"{c2} (Rank #{int(r2['rank'])})", f"{int(r2[v_col]):,}", f"{r2['share_pct']:.2f}% share")
        ratio = (r1[v_col] / r2[v_col]) if r2[v_col] else 0
        m3.metric("Volume Ratio (A / B)", f"{ratio:.2f}x", f"{int(r1[v_col] - r2[v_col]):+,} studies")

        cmp_df = pd.DataFrame({
            "Country": [c1, c2],
            "Studies": [int(r1[v_col]), int(r2[v_col])],
            "Share (%)": [r1["share_pct"], r2["share_pct"]],
        })
        fig_cmp = px.bar(
            cmp_df,
            x="Country",
            y="Studies",
            color="Country",
            text="Studies",
            custom_data=["Share (%)"],
            color_discrete_sequence=["#3b82f6", "#10b981"],
            template="plotly_dark",
        )
        max_y = cmp_df["Studies"].max() * 1.25
        fig_cmp.update_traces(
            texttemplate="%{text:,}",
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>Studies: %{y:,}<br>Share: %{customdata[0]:.2f}%<extra></extra>",
        )
        fig_cmp.update_layout(
            showlegend=False,
            height=380,
            margin=dict(l=50, r=20, t=45, b=20),
            yaxis=dict(range=[0, max_y], title="Studies", automargin=True),
            xaxis=dict(automargin=True),
        )
        st.plotly_chart(fig_cmp, width="stretch")









