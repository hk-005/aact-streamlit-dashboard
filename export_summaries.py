import json
from pathlib import Path
import pandas as pd
import psycopg2

DB_CONFIG = {
    "host": "localhost",
    "port": 5433,
    "dbname": "aact_combo2",
    "user": "postgres",
    "password": "analyst123",
}

OUT_DIR = Path(r"D:\AACT_Work\data_summary")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def query_df(conn, sql):
    return pd.read_sql_query(sql, conn)


def main():
    with psycopg2.connect(**DB_CONFIG) as conn:
        kpis = query_df(
            conn,
            """
            SELECT
                (SELECT COUNT(*) FROM studies) AS total_studies,
                (SELECT COUNT(*) FROM studies WHERE overall_status = 'COMPLETED') AS completed_studies,
                (SELECT COUNT(*) FROM studies WHERE overall_status = 'RECRUITING') AS recruiting_studies,
                (SELECT COUNT(DISTINCT name) FROM countries WHERE removed IS NOT TRUE) AS active_countries,
                (SELECT COUNT(*) FROM facilities) AS total_sites,
                (SELECT COUNT(DISTINCT name) FROM sponsors) AS unique_sponsors,
                (SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY enrollment)
                 FROM studies WHERE enrollment > 0) AS median_enrollment;
            """,
        ).iloc[0]

        kpi_payload = {k: (int(v) if pd.notna(v) else 0) for k, v in kpis.items()}
        (OUT_DIR / "kpis.json").write_text(json.dumps(kpi_payload, indent=2), encoding="utf-8")

        query_df(
            conn,
            """
            SELECT name AS country, COUNT(DISTINCT nct_id) AS studies
            FROM countries
            WHERE removed IS NOT TRUE AND name IS NOT NULL
            GROUP BY name
            ORDER BY studies DESC;
            """,
        ).to_csv(OUT_DIR / "countries_summary.csv", index=False)

        query_df(
            conn,
            """
            SELECT COALESCE(agency_class, 'UNKNOWN') AS agency_class,
                   COUNT(*) AS sponsor_rows,
                   COUNT(DISTINCT nct_id) AS studies
            FROM sponsors
            WHERE lead_or_collaborator = 'lead'
            GROUP BY agency_class
            ORDER BY studies DESC;
            """,
        ).to_csv(OUT_DIR / "agency_summary.csv", index=False)

        query_df(
            conn,
            """
            SELECT SUBSTRING(start_date FROM 1 FOR 4)::INT AS year,
                   COUNT(*) AS studies
            FROM studies
            WHERE start_date ~ '^[0-9]{4}'
              AND SUBSTRING(start_date FROM 1 FOR 4)::INT BETWEEN 2000 AND 2026
            GROUP BY year
            ORDER BY year;
            """,
        ).to_csv(OUT_DIR / "yearly_starts.csv", index=False)

        query_df(
            conn,
            """
            SELECT city, country, COUNT(*) AS sites
            FROM facilities
            WHERE city IS NOT NULL AND country IS NOT NULL
            GROUP BY city, country
            ORDER BY sites DESC
            LIMIT 50;
            """,
        ).to_csv(OUT_DIR / "top_cities.csv", index=False)

        query_df(
            conn,
            """
            SELECT name AS sponsor,
                   COALESCE(agency_class, 'UNKNOWN') AS agency_class,
                   COUNT(DISTINCT nct_id) AS trials
            FROM sponsors
            WHERE lead_or_collaborator = 'lead' AND name IS NOT NULL
            GROUP BY name, agency_class
            ORDER BY trials DESC
            LIMIT 100;
            """,
        ).to_csv(OUT_DIR / "top_sponsors.csv", index=False)

        query_df(
            conn,
            """
            SELECT COALESCE(s.phase, 'N/A') AS phase,
                   COALESCE(sp.agency_class, 'UNKNOWN') AS agency_class,
                   COUNT(DISTINCT s.nct_id) AS trials
            FROM studies s
            JOIN sponsors sp ON sp.nct_id = s.nct_id AND sp.lead_or_collaborator = 'lead'
            GROUP BY phase, agency_class
            ORDER BY trials DESC;
            """,
        ).to_csv(OUT_DIR / "phase_agency.csv", index=False)

    print(f"Exported summary files to {OUT_DIR}")


if __name__ == "__main__":
    main()