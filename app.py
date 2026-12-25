"""One-page demo of the resale price model. Run `python train.py` once, then:

    streamlit run app.py
"""
import json

import joblib
import pandas as pd
import streamlit as st

from features import edit_features
from mrt_distance import SALES_CSV, add_mrt_distance
from train import METRICS_JSON, MODEL_PATH

# On the test sales, estimates from about this price upwards tended to be too low.
LOW_BIAS_FROM = 900_000


@st.cache_data
def load_sales():
    return edit_features(pd.read_csv(SALES_CSV))


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def options(rows, column):
    return sorted(rows[column].unique())


st.set_page_config(page_title="HDB Resale Price Predictor")
st.title("HDB Resale Price Predictor")

if not MODEL_PATH.exists():
    st.error("No saved model found. Run `python train.py` first.")
    st.stop()

sales = load_sales()
latest = sales["month"].max()
st.write(f"Estimates what a flat would sell for in {pd.Timestamp(latest):%B %Y}, the latest month in the data. "
         "It does not forecast future prices.")

# Each choice narrows the next, so only flats that exist in the sales data can be picked.
left, right = st.columns(2)
street = left.selectbox("Street", options(sales, "street_name"))
on_street = sales[sales["street_name"] == street]
block = right.selectbox("Block", options(on_street, "block"))
in_block = on_street[on_street["block"] == block]
flat_type = left.selectbox("Flat type", options(in_block, "flat_type"))
flats = in_block[in_block["flat_type"] == flat_type]
flat_model = right.selectbox("Flat model", options(flats, "flat_model"))
flats = flats[flats["flat_model"] == flat_model]
floor_area = left.selectbox("Floor area (sqm)", options(flats, "floor_area_sqm"), format_func=lambda x: f"{x:g}")
storey = right.selectbox("Storey", options(in_block, "storey_range"))

# The lease runs down one month per month since the flat's most recent sale.
last_sale = flats.loc[flats["months_since_2017"].idxmax()]
lease = int(last_sale["remaining_lease_months"] - (sales["months_since_2017"].max() - last_sale["months_since_2017"]))

if st.button("Predict price", type="primary"):
    flat = pd.DataFrame([{
        "month": latest,
        "town": last_sale["town"],
        "flat_type": flat_type,
        "block": block,
        "street_name": street,
        "storey_range": storey,
        "floor_area_sqm": floor_area,
        "flat_model": flat_model,
        "remaining_lease": f"{lease // 12} years {lease % 12} months",
    }])
    flat = add_mrt_distance(edit_features(flat))
    price = float(load_model().predict(flat)[0])

    # 80% of test errors were within this share of the actual price, so solve for the actual price.
    error = json.loads(METRICS_JSON.read_text())["abs_pct_error_p80"] / 100
    low, high = price / (1 + error), price / (1 - error)

    # No $ signs in text: Streamlit renders text between two of them as maths.
    st.metric("Estimated price (SGD)", f"{round(price, -3):,.0f}")
    st.write(f"**Likely range:** {round(low, -3):,.0f} to {round(high, -3):,.0f}. "
             f"About 80% of 2026 test sales fell within a range this wide.")
    if price >= LOW_BIAS_FROM:
        st.warning("The model tends to predict too low at this price level, and the range is less reliable.")
    st.write(f"**Town:** {last_sale['town'].title()}  \n"
             f"**Nearest MRT/LRT:** {flat['dist_mrt_m'].iloc[0]:,.0f} m in a straight line  \n"
             f"**Remaining lease:** about {lease // 12} years {lease % 12} months")

    st.subheader(f"Recent {flat_type.lower()} sales on this street")
    recent = on_street[on_street["flat_type"] == flat_type].sort_values("month", ascending=False).head(8)
    st.dataframe(
        recent[["month", "block", "storey_range", "floor_area_sqm", "resale_price"]],
        hide_index=True,
        column_config={
            "month": "Month", "block": "Block", "storey_range": "Storey", "floor_area_sqm": "Floor area (sqm)",
            "resale_price": st.column_config.NumberColumn("Price (SGD)", format="localized"),
        },
    )
