CREATE TABLE IF NOT EXISTS studies (
    nct_id TEXT PRIMARY KEY,
    brief_title TEXT,
    study_type TEXT,
    phase TEXT,
    overall_status TEXT,
    enrollment NUMERIC,
    enrollment_type TEXT,
    start_date TEXT,
    completion_date TEXT,
    results_first_submitted_date TEXT
);

CREATE TABLE IF NOT EXISTS sponsors (
    id BIGINT PRIMARY KEY,
    nct_id TEXT,
    agency_class TEXT,
    lead_or_collaborator TEXT,
    name TEXT
);

CREATE TABLE IF NOT EXISTS facilities (
    id BIGINT PRIMARY KEY,
    nct_id TEXT,
    name TEXT,
    city TEXT,
    state TEXT,
    country TEXT,
    status TEXT
);

CREATE TABLE IF NOT EXISTS countries (
    id BIGINT PRIMARY KEY,
    nct_id TEXT,
    name TEXT,
    removed BOOLEAN
);

CREATE INDEX IF NOT EXISTS idx_sponsors_nct ON sponsors(nct_id);
CREATE INDEX IF NOT EXISTS idx_facilities_nct ON facilities(nct_id);
CREATE INDEX IF NOT EXISTS idx_countries_nct ON countries(nct_id);




SELECT
    (SELECT COUNT(*) FROM studies) AS studies_cnt,
    (SELECT COUNT(*) FROM sponsors) AS sponsors_cnt,
    (SELECT COUNT(*) FROM facilities) AS facilities_cnt,
    (SELECT COUNT(*) FROM countries) AS countries_cnt;



