"""
Karachi Housing Finder: ETL, SQLite queries, and closest-home matching.
"""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

AREA_MAP = {
    "dha phase 6": "DHA Phase 6",
    "dha-6": "DHA Phase 6",
    "clifton": "Clifton",
    "pechs": "PECHS",
    "gulshan-e-iqbal": "Gulshan-e-Iqbal",
    "gulshan": "Gulshan-e-Iqbal",
    "north nazimabad": "North Nazimabad",
    "bahria town": "Bahria Town",
}
MATCH_FEATURE_COLS = ["bedrooms", "sqft", "price_crore"]
CLEAN_COLUMNS = [
    "listing_id", "title", "area_id", "area_name", "bedrooms", "baths",
    "sqft", "price_crore", "year_built",
]


def run_housing_etl(
    areas_df: pd.DataFrame,
    raw_listings_df: pd.DataFrame,
    db_path: Path,
) -> tuple[pd.DataFrame, dict]:
    """Clean raw listings, persist normalized tables, and write a quality report."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    areas = areas_df.copy()
    clean = raw_listings_df.copy()
    report = {"raw_listings": int(len(clean))}

    before = len(clean)
    clean = clean.drop_duplicates(subset=["listing_id"], keep="first").copy()
    report["duplicates_removed"] = int(before - len(clean))

    clean["area_name"] = (
        clean["area_raw"].astype("string").str.strip().str.lower().map(AREA_MAP)
    )
    area_lookup = dict(zip(areas["area_name"], areas["area_id"]))
    clean["area_id"] = clean["area_name"].map(area_lookup)

    # Do not silently discard rows with unmapped neighborhoods.
    unmapped_count = int(clean["area_id"].isna().sum())
    report["unmapped_areas_dropped"] = unmapped_count
    clean = clean.dropna(subset=["area_id"]).copy()

    clean["price_crore"] = pd.to_numeric(clean["price_crore"], errors="coerce")
    clean["bedrooms"] = pd.to_numeric(clean["bedrooms"], errors="coerce")
    clean["baths"] = pd.to_numeric(clean["baths"], errors="coerce")
    clean["sqft"] = pd.to_numeric(clean["sqft"], errors="coerce")
    clean["year_built"] = pd.to_numeric(clean["year_built"], errors="coerce").astype("Int64")

    before = len(clean)
    clean = clean.loc[clean["price_crore"].notna() & (clean["price_crore"] > 0)].copy()
    report["negative_prices_dropped"] = int(before - len(clean))

    if not clean.empty:
        q1 = float(clean["price_crore"].quantile(0.25))
        q3 = float(clean["price_crore"].quantile(0.75))
        iqr = q3 - q1
        upper_limit = q3 + 1.5 * iqr
        before = len(clean)
        clean = clean.loc[clean["price_crore"] <= upper_limit].copy()
        report["price_outlier_upper_limit_crore"] = round(float(upper_limit), 4)
        report["outlier_prices_dropped"] = int(before - len(clean))
    else:
        report["price_outlier_upper_limit_crore"] = None
        report["outlier_prices_dropped"] = 0

    report["missing_year_built_kept"] = int(clean["year_built"].isna().sum())
    clean = clean[CLEAN_COLUMNS].copy()
    clean = clean.sort_values("listing_id").reset_index(drop=True)
    report["clean_listings"] = int(len(clean))
    report["areas_saved"] = int(len(areas))

    # Write normalized tables on every run, so the ETL is repeatable.
    with sqlite3.connect(db_path) as conn:
        areas.to_sql("areas", conn, if_exists="replace", index=False)
        clean.to_sql("listings", conn, if_exists="replace", index=False)

    report_path = db_path.parent / "quality_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return clean, report


def query_all_listings(db_path: Path) -> pd.DataFrame:
    """Return all cleaned listings with neighborhood and zone using an INNER JOIN."""
    sql = """
        SELECT
            l.listing_id, l.title, a.area_name, a.zone,
            l.bedrooms, l.baths, l.sqft, l.price_crore, l.year_built,
            ROUND(l.price_crore * 10000000.0 / NULLIF(l.sqft, 0), 2) AS price_per_sqft_pkr
        FROM listings AS l
        INNER JOIN areas AS a ON l.area_id = a.area_id
        ORDER BY l.listing_id ASC
    """
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def query_area_summary(db_path: Path, min_listings: int = 1) -> pd.DataFrame:
    """Summarize active areas with a parameterized HAVING clause."""
    sql = """
        SELECT
            a.area_name,
            a.zone,
            COUNT(l.listing_id) AS listing_count,
            ROUND(AVG(l.price_crore), 2) AS avg_price_crore,
            ROUND(AVG(l.sqft), 0) AS avg_sqft
        FROM listings AS l
        INNER JOIN areas AS a ON l.area_id = a.area_id
        GROUP BY a.area_name, a.zone
        HAVING COUNT(l.listing_id) >= ?
        ORDER BY avg_price_crore DESC
    """
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=(int(min_listings),))


def query_empty_areas(db_path: Path) -> pd.DataFrame:
    """Return all areas with no listings using LEFT JOIN and IS NULL."""
    sql = """
        SELECT a.area_id, a.area_name, a.zone
        FROM areas AS a
        LEFT JOIN listings AS l ON a.area_id = l.area_id
        WHERE l.listing_id IS NULL
        ORDER BY a.area_name ASC
    """
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def find_similar_homes(
    listings_df: pd.DataFrame,
    target_bedrooms: int,
    target_sqft: int,
    target_price_crore: float,
    top_n: int = 5,
) -> pd.DataFrame:
    """Rank homes by min-max-scaled Euclidean distance to a buyer's target."""
    result = listings_df.copy()
    if result.empty:
        result["match_pct"] = pd.Series(dtype=float)
        return result.head(max(0, int(top_n)))

    raw_matrix = result[MATCH_FEATURE_COLS].to_numpy(dtype=np.float64)
    col_min = raw_matrix.min(axis=0)
    col_max = raw_matrix.max(axis=0)
    safe_span = np.where((col_max - col_min) == 0, 1.0, col_max - col_min)
    norm_matrix = (raw_matrix - col_min) / safe_span

    target_raw = np.array(
        [float(target_bedrooms), float(target_sqft), float(target_price_crore)],
        dtype=np.float64,
    )
    target_norm = (target_raw - col_min) / safe_span

    max_dist = float(np.sqrt(len(MATCH_FEATURE_COLS)))
    distances = np.linalg.norm(norm_matrix - target_norm, axis=1)
    result["match_pct"] = [
        round(max(0.0, 1.0 - float(distance) / max_dist) * 100, 1)
        for distance in distances
    ]
    result = result.sort_values(
        ["match_pct", "listing_id"], ascending=[False, True]
    ).reset_index(drop=True)
    return result.head(max(0, int(top_n)))
