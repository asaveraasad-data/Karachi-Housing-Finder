# Karachi Housing Finder

A Streamlit sample-property explorer built around a repeatable Pandas → SQLite ETL pipeline.

## Run locally (Windows PowerShell)

```powershell
cd karachi_housing_assignment
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py -m pytest -v tests/test_housing.py
py -m streamlit run app.py
```

## Project contents

- `housing_service.py`: ETL, SQLite joins/aggregations, and min-max + Euclidean home matcher.
- `app.py`: Streamlit interface, neighborhood SQL explorer, three charts, and raw/clean audit.
- `data/raw/`: original source CSVs; intentionally unchanged.
- `data/cleaned/`: generated SQLite database and `quality_report.json`.
- `tests/`: original assignment tests.

## Data notes

The pipeline removes duplicate listing IDs, drops non-positive prices and prices above the
Q3 + 1.5 × IQR threshold, standardizes neighborhood names, and retains blank `year_built`
values. The match percentage is a relative similarity score, not a valuation or guarantee.
The charts describe this small cleaned sample and should not be interpreted as market-wide
or causal evidence.
