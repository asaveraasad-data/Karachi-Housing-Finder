"""Streamlit dashboard for the Karachi Housing Finder."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from housing_service import (
    find_similar_homes,
    query_all_listings,
    query_area_summary,
    query_empty_areas,
    run_housing_etl,
)

BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "cleaned"
DB_PATH = CLEAN_DIR / "karachi_housing.db"

st.set_page_config(page_title="Karachi Housing Finder", page_icon="🏠", layout="wide")
st.title("Karachi Housing Finder")
st.caption(
    "Explore cleaned sample listings, compare asking prices, and find homes closest "
    "to your selected bedrooms, floor area, and budget."
)

areas_raw_df = pd.read_csv(RAW_DIR / "areas.csv")
listings_raw_df = pd.read_csv(RAW_DIR / "listings_raw.csv")

# Always rebuild from untouched raw files so the app reflects the current source data.
_, report = run_housing_etl(areas_raw_df, listings_raw_df, DB_PATH)
listings_df = query_all_listings(DB_PATH)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Raw listings", report["raw_listings"])
c2.metric("Duplicates removed", report["duplicates_removed"])
c3.metric("Invalid / outlier prices removed",
          report["negative_prices_dropped"] + report["outlier_prices_dropped"])
c4.metric("Clean homes", report["clean_listings"])

st.divider()
view = st.radio(
    "Choose a view",
    ["Find similar homes", "Neighborhood SQL explorer", "Market charts", "Raw vs clean audit"],
    horizontal=True,
)

if view == "Find similar homes":
    st.subheader("Describe the home you are looking for")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        bedrooms = st.radio("Bedrooms", [2, 3, 4, 5], index=1, horizontal=True)
    with col2:
        sqft = st.slider("Area (sq ft)", 900, 4500, 1800, 50)
    with col3:
        budget = st.slider("Budget (PKR Crore)", 1.0, 12.0, 3.8, 0.1)
    with col4:
        areas = ["All neighborhoods"] + sorted(listings_df["area_name"].unique().tolist())
        chosen_area = st.selectbox("Neighborhood", areas)

    candidates = listings_df if chosen_area == "All neighborhoods" else listings_df[
        listings_df["area_name"] == chosen_area
    ]
    matches = find_similar_homes(
        candidates,
        target_bedrooms=bedrooms,
        target_sqft=sqft,
        target_price_crore=budget,
        top_n=5,
    )
    st.markdown("**Closest matching homes**")
    if matches.empty:
        st.info("No homes are available for this neighborhood filter.")
    else:
        st.dataframe(matches, use_container_width=True, hide_index=True)
        st.caption(
            "Match percentage is a relative similarity score based on scaled bedrooms, "
            "floor area, and asking price. It is not a guarantee of suitability or value."
        )

elif view == "Neighborhood SQL explorer":
    st.subheader("Neighborhoods and listing coverage")
    min_listings = st.radio("Minimum listings per neighborhood", [1, 3, 4], horizontal=True)
    left, right = st.columns(2)
    with left:
        st.markdown("**Active neighborhoods (INNER JOIN + HAVING)**")
        st.dataframe(query_area_summary(DB_PATH, min_listings), use_container_width=True, hide_index=True)
    with right:
        st.markdown("**Neighborhoods with zero listings (LEFT JOIN)**")
        empty_areas = query_empty_areas(DB_PATH)
        st.dataframe(empty_areas, use_container_width=True, hide_index=True)
        if not empty_areas.empty:
            st.caption("These neighborhoods are present in the area reference table but have no matching property rows.")

elif view == "Market charts":
    st.subheader("Karachi housing market — sample listing analysis")
    sns.set_theme(style="whitegrid")

    # Chart 1: median price by neighborhood; only neighborhoods with listings are plotted.
    median_by_area = (
        listings_df.groupby("area_name", as_index=False)["price_crore"]
        .median()
        .sort_values("price_crore", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=median_by_area, x="area_name", y="price_crore", hue="area_name",
                legend=False, ax=ax)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Neighborhood")
    ax.set_ylabel("Median asking price (PKR Crore)")
    ax.set_title("Median Asking Price by Neighborhood")
    ax.tick_params(axis="x", rotation=20)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3, fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "**How to read:** Each bar is the median asking price among cleaned listings "
        "in that neighborhood. Taller bars indicate a higher median. Neighborhoods "
        "with zero listings are shown separately in the SQL Explorer, not as zero-price homes."
    )

    # Chart 2: preserve the requested 2, 3, 4, 5 bedroom order.
    median_by_bed = listings_df.groupby("bedrooms")["price_crore"].median().reindex([2, 3, 4, 5])
    bed_chart = median_by_bed.rename("median_price").reset_index()
    bed_chart["bed_label"] = bed_chart["bedrooms"].astype(str) + " Bed"
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=bed_chart, x="bed_label", y="median_price", color="steelblue", ax=ax)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Bedrooms")
    ax.set_ylabel("Median asking price (PKR Crore)")
    ax.set_title("Median Asking Price by Bedrooms")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3, fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "**How to read:** Compare the median asking price for homes with 2, 3, 4, "
        "or 5 bedrooms. This describes this cleaned sample only; it does not prove "
        "that adding a bedroom causes a particular price increase."
    )

    # Chart 3: each point is one cleaned home.
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.scatterplot(
        data=listings_df, x="sqft", y="price_crore", hue="area_name",
        s=110, alpha=0.85, ax=ax,
    )
    ax.set_xlabel("Area (sq ft)")
    ax.set_ylabel("Asking price (PKR Crore)")
    ax.set_title("Home Size vs Asking Price")
    ax.legend(title="Neighborhood", loc="best")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "**How to read:** Each dot represents one cleaned listing. Moving right "
        "means more floor area; moving up means a higher asking price. Colors identify "
        "the neighborhood. A relationship in this sample is descriptive, not causal."
    )

elif view == "Raw vs clean audit":
    st.subheader("Data quality audit")
    left, right = st.columns(2)
    with left:
        st.markdown("**Untouched raw listings**")
        st.dataframe(listings_raw_df, use_container_width=True, hide_index=True)
    with right:
        st.markdown("**Cleaned listings**")
        st.dataframe(listings_df, use_container_width=True, hide_index=True)
        st.markdown("**Quality report**")
        st.json(report)
