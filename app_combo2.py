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
        col.metric(label.replace("_", " ").title(), fmt_num(value))

    if row2:
        cols2 = st.columns(4)
        for idx, (label, value) in enumerate(row2):
            cols2[idx].metric(label.replace("_", " ").title(), fmt_num(value))

st.info(
    "Display note: Raw AACT codes are mapped to readable labels for presentation (**OTHER** → Academic / Hospitals / NGOs, "
    "**None / blank phase** → Observational / Unphased). Toggle the sidebar checkboxes to isolate named sponsors and clinical phases."
)

st.divider()

# --- Tabs ---
tab_overview, tab_geo, tab_sponsors, tab_data = st.tabs(
    ["Overview & Trends", "Global Footprint", "Sponsors & Phases", "Data Explorer"]
)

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
                st.plotly_chart(fig_yr, use_container_width=True)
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
                st.plotly_chart(fig_ag, use_container_width=True)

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
            st.plotly_chart(fig_yoy, use_container_width=True)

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
            st.plotly_chart(fig_map, use_container_width=True)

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
                st.plotly_chart(fig_c, use_container_width=True)

    with g2:
        st.subheader(f"Top {top_n} Cities (by Trial Sites)")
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
                    labels={val_col: "Trial Sites", city_col: "City"},
                    template="plotly_dark",
                )
                fig_ct.update_traces(
                    hovertemplate="<b>%{y}</b><br>Trial Sites: %{x:,}<br>Share: %{customdata[0]:.2f}%<extra></extra>"
                )
                fig_ct.update_layout(coloraxis_showscale=False, margin=dict(l=10, r=20, t=20, b=10), height=420)
                st.plotly_chart(fig_ct, use_container_width=True)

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
            st.plotly_chart(fig_conc, use_container_width=True)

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
                st.plotly_chart(fig_pa, use_container_width=True)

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
                st.plotly_chart(fig_norm, use_container_width=True)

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
            st.plotly_chart(fig_tree, use_container_width=True)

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
# === TAB 4: DATA EXPLORER ===
with tab_data:
    st.subheader("Summary Tables & Visual Preview")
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

    if not selected_df.empty:
        num_c = find_num_col(selected_df)
        if choice == "Yearly Starts" and num_c:
            y_c = find_col(selected_df, ["year", "start_year"])
            fig_tbl = px.line(
                selected_df.sort_values(y_c),
                x=y_c,
                y=num_c,
                markers=True,
                title="Yearly Starts Trend (Line Chart)",
                template="plotly_dark",
            )
            fig_tbl.update_xaxes(type="category")
            fig_tbl.update_traces(hovertemplate="<b>%{x}</b><br>Trials: %{y:,}<extra></extra>")
            fig_tbl.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_tbl, use_container_width=True)
        elif choice == "Phase by Agency" and num_c:
            p_c = find_col(selected_df, ["phase"], 0)
            a_c = find_col(selected_df, ["agency_class", "agency"], 1)
            df_plot = filter_known_agencies(selected_df, a_c)
            df_plot[p_c] = clean_phase_label(df_plot[p_c])
            df_plot[a_c] = clean_agency_label(df_plot[a_c])
            df_plot = df_plot.groupby([p_c, a_c], as_index=False)[num_c].sum()
            fig_tbl = px.bar(
                df_plot,
                x=p_c,
                y=num_c,
                color=a_c,
                barmode="stack",
                title="Phase by Agency Breakdown",
                template="plotly_dark",
            )
            fig_tbl.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_tbl, use_container_width=True)
        elif num_c:
            cat_c = selected_df.columns[0]
            df_plot = selected_df.sort_values(num_c, ascending=False).head(top_n).copy()
            if choice == "Agency Summary":
                df_plot = filter_known_agencies(df_plot, cat_c)
                df_plot[cat_c] = clean_agency_label(df_plot[cat_c])
            fig_tbl = px.bar(
                df_plot,
                x=cat_c,
                y=num_c,
                color=num_c,
                color_continuous_scale="Teal",
                title=f"{choice} (Top {len(df_plot)})",
                template="plotly_dark",
            )
            fig_tbl.update_traces(hovertemplate="<b>%{x}</b><br>Count: %{y:,}<extra></extra>")
            fig_tbl.update_layout(coloraxis_showscale=False, height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_tbl, use_container_width=True)

    render_dataframe(selected_df, key=f"explorer_{choice}", height=420)
    if not selected_df.empty:
        st.download_button(
            label=f"Download {filenames[choice]}",
            data=selected_df.to_csv(index=False).encode("utf-8"),
            file_name=filenames[choice],
            mime="text/csv",
        )


# === TAB 4: EXECUTIVE SUMMARY ===
with tab_summary:
    st.subheader("Executive Summary & Scorecard")
    st.caption("Consolidated cross-tab takeaways, methodology notes, and a downloadable report aligned with your active sidebar filters.")

    summary_rows = []

    if kpis:
        for k, v in kpis.items():
            summary_rows.append({"Section": "Dataset Scale", "Metric": k.replace("_", " ").title(), "Value": fmt_num(v)})

    if not yearly.empty and find_num_col(yearly):
        y_col = find_col(yearly, ["year", "start_year"])
        v_col = find_num_col(yearly)
        yr_s = yearly.sort_values(y_col)
        peak_r = yr_s.loc[yr_s[v_col].idxmax()]
        start_r, end_r = yr_s.iloc[0], yr_s.iloc[-1]
        g_pct = ((end_r[v_col] - start_r[v_col]) / start_r[v_col] * 100) if start_r[v_col] else 0
        summary_rows.extend([
            {"Section": "Trends", "Metric": "Selected Year Range", "Value": f"{int(start_r[y_col])} - {int(end_r[y_col])}"},
            {"Section": "Trends", "Metric": "Peak Registration Year", "Value": f"{int(peak_r[y_col])} ({int(peak_r[v_col]):,} trials)"},
            {"Section": "Trends", "Metric": "Period Growth (%)", "Value": f"{g_pct:+,.1f}%"},
        ])

    if not agency.empty and find_num_col(agency):
        cat_col = find_col(agency, ["agency_class", "agency"])
        v_col = find_num_col(agency)
        ag_c = filter_known_agencies(agency, cat_col)
        ag_c[cat_col] = clean_agency_label(ag_c[cat_col])
        ag_s = ag_c.sort_values(v_col, ascending=False)
        if not ag_s.empty:
            tot_ag = ag_s[v_col].sum()
            top_a = ag_s.iloc[0]
            summary_rows.append({
                "Section": "Funding",
                "Metric": "Top Agency Class",
                "Value": f"{top_a[cat_col]} ({int(top_a[v_col]):,} | {top_a[v_col]/tot_ag*100:.1f}%)",
            })

    if not countries.empty and find_num_col(countries):
        c_col = find_col(countries, ["country", "name"])
        v_col = find_num_col(countries)
        c_s = countries.sort_values(v_col, ascending=False)
        tot_c = c_s[v_col].sum()
        top_c = c_s.iloc[0]
        top_n_pct = (c_s.head(top_n)[v_col].sum() / tot_c * 100) if tot_c else 0
        summary_rows.extend([
            {"Section": "Geography", "Metric": "Top Country (Studies)", "Value": f"{top_c[c_col]} ({int(top_c[v_col]):,} | {top_c[v_col]/tot_c*100:.1f}%)"},
            {"Section": "Geography", "Metric": f"Top {top_n} Countries Share", "Value": f"{top_n_pct:.1f}%"},
        ])

    if not cities.empty and find_num_col(cities):
        city_col = find_col(cities, ["city", "name"])
        v_col = find_num_col(cities)
        top_ct = cities.sort_values(v_col, ascending=False).iloc[0]
        summary_rows.append({
            "Section": "Geography",
            "Metric": "Top City (Trial Sites)",
            "Value": f"{top_ct[city_col]} ({int(top_ct[v_col]):,} sites)",
        })

    if not sponsors.empty and find_num_col(sponsors):
        s_col = find_col(sponsors, ["name", "sponsor"])
        v_col = find_num_col(sponsors)
        top_sp = sponsors.sort_values(v_col, ascending=False).iloc[0]
        summary_rows.append({
            "Section": "Sponsors",
            "Metric": "Top Named Sponsor",
            "Value": f"{top_sp[s_col]} ({int(top_sp[v_col]):,} trials)",
        })

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
        st.download_button(
            label="Download Executive Summary (CSV)",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name="aact_executive_summary.csv",
            mime="text/csv",
        )

    st.divider()
    m1, m2 = st.columns(2)
    with m1:
        st.subheader("Methodology & Definitions")
        st.markdown(
            """
            - **Data Source:** Aggregated CSV/JSON exports from PostgreSQL loaded with AACT (*ClinicalTrials.gov*) tables: *Studies, Sponsors, Facilities, and Countries*.
            - **Studies vs. Trial Sites:** Country views count **distinct studies** per country, while city views count **trial sites (facilities)**—avoiding misleading comparisons.
            - **Log-Scaled World Map:** Uses a base-10 log color scale so secondary research hubs remain visible alongside the United States.
            """
        )
    with m2:
        st.subheader("Label Mapping")
        st.markdown(
            """
            - **OTHER → Academic / Hospitals / NGOs:** Catch-all sponsor class for non-industry institutions.
            - **OTHER_GOV → Government:** Non-US and regional government agencies.
            - **None / Blank Phase → Observational / Unphased:** Studies without an assigned clinical trial phase.
            - **UNKNOWN / AMBIG:** Hidden from visual charts (0.01% of records) for readability.
            """
        )
