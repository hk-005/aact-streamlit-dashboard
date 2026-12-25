import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="AACT Global Footprint & Sponsorship",
    page_icon="🌍",
    layout="wide",
)

DATA_DIR = Path(__file__).parent / "data_summary"

kpis = json.loads((DATA_DIR / "kpis.json").read_text(encoding="utf-8"))
countries_df = pd.read_csv(DATA_DIR / "countries_summary.csv")
agency_df = pd.read_csv(DATA_DIR / "agency_summary.csv")
yearly_df = pd.read_csv(DATA_DIR / "yearly_starts.csv")
cities_df = pd.read_csv(DATA_DIR / "top_cities.csv")
sponsors_df = pd.read_csv(DATA_DIR / "top_sponsors.csv")
phase_agency_df = pd.read_csv(DATA_DIR / "phase_agency.csv")

st.title("🌍 Clinical Trials: Global Footprint & Sponsorship")
st.caption("Pre-aggregated from AACT Combination 2 (6.01M+ PostgreSQL rows) for fast public hosting")

# Sidebar filters
st.sidebar.title("Filters")
agency_choices = sorted(agency_df["agency_class"].dropna().unique().tolist())
selected_agencies = st.sidebar.multiselect("Lead Sponsor Agency Class", agency_choices)

country_choices = countries_df["country"].dropna().head(50).tolist()
selected_countries = st.sidebar.multiselect("Focus Countries (Top 50)", country_choices)

# KPI row
total_st = max(kpis["total_studies"], 1)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Studies", f"{kpis['total_studies']:,}")
c2.metric("Completed", f"{kpis['completed_studies']:,}", f"{kpis['completed_studies'] / total_st * 100:.1f}%")
c3.metric("Active Countries", f"{kpis['active_countries']:,}")
c4.metric("Median Enrollment", f"{kpis['median_enrollment']:,}")

st.divider()

tab1, tab2, tab3 = st.tabs(["Overview & Map", "Sponsors & Phases", "Trial Sites"])

with tab1:
    left, right = st.columns(2)
    with left:
        st.subheader("Top 15 Countries by Trials")
        c_view = countries_df.copy()
        if selected_countries:
            c_view = c_view[c_view["country"].isin(selected_countries)]
        c_top = c_view.head(15).sort_values("studies")
        fig_c = px.bar(c_top, x="studies", y="country", orientation="h", text_auto=",")
        fig_c.update_layout(height=420, margin=dict(l=0, r=10, t=10, b=0))
        st.plotly_chart(fig_c, width="stretch")

    with right:
        st.subheader("Lead Sponsors by Agency Class")
        a_view = agency_df.copy()
        if selected_agencies:
            a_view = a_view[a_view["agency_class"].isin(selected_agencies)]
        fig_a = px.pie(a_view, names="agency_class", values="studies", hole=0.45)
        fig_a.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_a, width="stretch")

    st.subheader("World Choropleth Map")
    fig_map = px.choropleth(
        countries_df,
        locations="country",
        locationmode="country names",
        color="studies",
        hover_name="country",
        color_continuous_scale="Viridis",
    )
    fig_map.update_layout(height=480, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig_map, width="stretch")

    st.subheader("Trial Starts Over Time (2000–2026)")
    fig_y = px.area(yearly_df, x="year", y="studies", markers=True)
    fig_y.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig_y, width="stretch")

with tab2:
    s_view = sponsors_df.copy()
    p_view = phase_agency_df.copy()
    if selected_agencies:
        s_view = s_view[s_view["agency_class"].isin(selected_agencies)]
        p_view = p_view[p_view["agency_class"].isin(selected_agencies)]

    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader("Top 25 Lead Sponsors")
        fig_s = px.bar(
            s_view.head(25).sort_values("trials"),
            x="trials",
            y="sponsor",
            color="agency_class",
            orientation="h",
        )
        fig_s.update_layout(height=580, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_s, width="stretch")

    with col2:
        st.subheader("Agency Class by Phase")
        fig_p = px.bar(p_view, x="phase", y="trials", color="agency_class", barmode="stack")
        fig_p.update_layout(height=580, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_p, width="stretch")

    st.dataframe(s_view, width="stretch")
    st.download_button(
        "Download Top Sponsors CSV",
        data=s_view.to_csv(index=False).encode("utf-8"),
        file_name="aact_combo2_top_sponsors.csv",
        mime="text/csv",
    )

with tab3:
    st.subheader("Top Cities by Trial Sites")
    city_view = cities_df.copy()
    if selected_countries:
        city_view = city_view[city_view["country"].isin(selected_countries)]
    city_view["label"] = city_view["city"] + ", " + city_view["country"]
    fig_city = px.bar(
        city_view.head(20).sort_values("sites"),
        x="sites",
        y="label",
        orientation="h",
        text_auto=",",
    )
    fig_city.update_layout(height=500, margin=dict(l=0, r=10, t=10, b=0))
    st.plotly_chart(fig_city, width="stretch")