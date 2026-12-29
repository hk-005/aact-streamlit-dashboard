import pandas as pd
import psycopg2
import streamlit as st

st.set_page_config(page_title="AACT Combination 2 Dashboard", layout="wide")
st.title("Clinical Trials: Global Footprint & Sponsorship")

DB_CONFIG = {
    "host": "localhost",
    "port": 5433,  # match the port that worked in load_combo2_full.py
    "dbname": "aact_combo2",
    "user": "postgres",
    "password": "analyst123",
}


@st.cache_data(ttl=600)
def run_query(sql):
    with psycopg2.connect(**DB_CONFIG) as conn:
        return pd.read_sql_query(sql, conn)


# KPI Row
kpis = run_query("""
    SELECT
        (SELECT COUNT(*) FROM studies) AS total_studies,
        (SELECT COUNT(DISTINCT name) FROM countries WHERE removed IS NOT TRUE) AS total_countries,
        (SELECT COUNT(*) FROM facilities) AS total_sites,
        (SELECT COUNT(DISTINCT name) FROM sponsors) AS unique_sponsors;
""").iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Studies", f"{int(kpis['total_studies']):,}")
c2.metric("Active Countries", f"{int(kpis['total_countries']):,}")
c3.metric("Total Trial Sites", f"{int(kpis['total_sites']):,}")
c4.metric("Unique Sponsors", f"{int(kpis['unique_sponsors']):,}")

st.divider()

# Top Countries & Sponsor Agency Classes
left, right = st.columns(2)

with left:
    st.subheader("Top 15 Countries by Trial Count")
    top_countries = run_query("""
        SELECT name AS country, COUNT(DISTINCT nct_id) AS studies
        FROM countries
        WHERE removed IS NOT TRUE AND name IS NOT NULL
        GROUP BY name
        ORDER BY studies DESC
        LIMIT 15;
    """)
    st.bar_chart(top_countries.set_index("country"))

with right:
    st.subheader("Lead Sponsors by Agency Class")
    sponsors_df = run_query("""
        SELECT COALESCE(agency_class, 'UNKNOWN') AS agency_class,
               COUNT(*) AS count
        FROM sponsors
        WHERE lead_or_collaborator = 'lead'
        GROUP BY agency_class
        ORDER BY count DESC;
    """)
    st.bar_chart(sponsors_df.set_index("agency_class"))

# Top Lead Sponsors Table
st.subheader("Top 20 Lead Sponsors")
top_sponsors = run_query("""
    SELECT name AS sponsor, agency_class, COUNT(DISTINCT nct_id) AS trials
    FROM sponsors
    WHERE lead_or_collaborator = 'lead' AND name IS NOT NULL
    GROUP BY name, agency_class
    ORDER BY trials DESC
    LIMIT 20;
""")
st.dataframe(top_sponsors, use_container_width=True)