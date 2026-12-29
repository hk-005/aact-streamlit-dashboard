import csv
import io
from pathlib import Path
import psycopg2

TXT_DIR = Path(r"D:\AACT_TXT")
DB_CONFIG = {
    "host": "localhost",
    "port": 5433,
    "dbname": "aact_combo2",
    "user": "postgres",
    "password": "analyst123",
}

SPECS = [
    (
        "studies",
        "studies.txt",
        [
            "nct_id",
            "brief_title",
            "study_type",
            "phase",
            "overall_status",
            "enrollment",
            "enrollment_type",
            "start_date",
            "completion_date",
            "results_first_submitted_date",
        ],
        "nct_id",
    ),
    (
        "sponsors",
        "sponsors.txt",
        ["id", "nct_id", "agency_class", "lead_or_collaborator", "name"],
        "id",
    ),
    (
        "facilities",
        "facilities.txt",
        ["id", "nct_id", "name", "city", "state", "country", "status"],
        "id",
    ),
    (
        "countries",
        "countries.txt",
        ["id", "nct_id", "name", "removed"],
        "id",
    ),
]


def load_table(cur, table, filename, keep_cols, pk):
    path = TXT_DIR / filename
    stage = f"_stage_{table}"
    col_sql = ", ".join(keep_cols)

    print(f"Loading {filename} -> {table} ...")

    cur.execute(f"DROP TABLE IF EXISTS {stage};")
    cur.execute(f"CREATE TEMP TABLE {stage} (LIKE {table});")

    copy_sql = (
        f"COPY {stage} ({col_sql}) FROM STDIN "
        f"WITH (FORMAT csv, DELIMITER '|', NULL '', QUOTE '\"')"
    )

    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="|", lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    batch_size = 50000
    total = 0

    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter="|")
        for row in reader:
            writer.writerow([row.get(c, "") or "" for c in keep_cols])
            total += 1
            if total % batch_size == 0:
                buf.seek(0)
                cur.copy_expert(copy_sql, buf)
                buf.seek(0)
                buf.truncate(0)
                print(f"  staged {total:,} rows...")

    if buf.tell() > 0:
        buf.seek(0)
        cur.copy_expert(copy_sql, buf)

    cur.execute(
        f"""
        INSERT INTO {table} ({col_sql})
        SELECT {col_sql} FROM {stage}
        ON CONFLICT ({pk}) DO NOTHING;
        """
    )
    cur.execute(f"SELECT COUNT(*) FROM {table};")
    final_count = cur.fetchone()[0]
    print(f"Done: {table} now has {final_count:,} rows.\n")


def main():
    csv.field_size_limit(2**31 - 1)
    conn = psycopg2.connect(**DB_CONFIG)
    conn.autocommit = False
    try:
        with conn.cursor() as cur:
            for table, filename, keep_cols, pk in SPECS:
                load_table(cur, table, filename, keep_cols, pk)
                conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()