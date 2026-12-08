import io
import os
import re
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

st.set_page_config(page_title="Hyderabad Real Estate Price Predictor", page_icon="🏡", layout="wide")

CSV_PATH = os.path.join(os.path.dirname(__file__), "hyderabad_housing.csv")

RENTAL_YIELD_BY_TYPE = {
    "Apartment": 0.036,
    "Independent House": 0.032,
    "Villa": 0.028,
    "Plot": 0.005,
}


def format_inr_lakhs(lakhs_val: float, use_rupee_symbol: bool = True) -> str:
    """Format a value in Lakhs into Crores/Lakhs display text."""
    prefix = "₹" if use_rupee_symbol else "Rs."
    if lakhs_val >= 100:
        return f"{prefix} {lakhs_val / 100.0:.2f} Cr ({lakhs_val:,.1f} L)"
    return f"{prefix} {lakhs_val:,.1f} Lakhs"


def parse_title(title: str) -> pd.Series:
    """Extract BHK count and standardized property category from listing title."""
    t = str(title).strip()
    bhk_match = re.search(r"(\d+)\s*BHK", t, re.IGNORECASE)
    bhk = int(bhk_match.group(1)) if bhk_match else 0

    if "Apartment" in t:
        ptype = "Apartment"
    elif "Villa" in t:
        ptype = "Villa"
    elif "Independent House" in t or "Independent Floor" in t:
        ptype = "Independent House"
    elif "Plot" in t:
        ptype = "Plot"
    else:
        ptype = "Apartment"
    return pd.Series([bhk, ptype])


@st.cache_resource
def load_and_train():
    if not os.path.exists(CSV_PATH):
        st.error(f"Dataset not found at {CSV_PATH}!")
        st.stop()

    df = pd.read_csv(CSV_PATH)
    df["location"] = df["location"].astype(str).str.strip()
    df["building_status"] = df["building_status"].astype(str).str.strip()
    df["area_insqft"] = pd.to_numeric(df["area_insqft"].astype(str).str.strip(), errors="coerce")
    df["rate_persqft"] = pd.to_numeric(df["rate_persqft"].astype(str).str.strip(), errors="coerce")
    df["price(L)"] = pd.to_numeric(df["price(L)"], errors="coerce")
    df = df.dropna(subset=["area_insqft", "price(L)"])

    df[["bhk", "property_type"]] = df["title"].apply(parse_title)

    # Filter anomalies
    df = df[(df["area_insqft"] >= 200) & (df["area_insqft"] <= 15000)]
    df = df[(df["price(L)"] >= 5) & (df["price(L)"] <= 2500)]

    # Keep localities with >= 8 entries; map rarer ones to 'Other'
    loc_counts = df["location"].value_counts()
    top_locations = sorted([loc for loc, count in loc_counts.items() if count >= 8 and loc != "Other"])
    df["location_clean"] = df["location"].apply(lambda x: x if x in top_locations else "Other")

    X_raw = df[["area_insqft", "bhk", "property_type", "building_status", "location_clean"]]
    X = pd.get_dummies(X_raw, drop_first=True)
    y = df["price(L)"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = XGBRegressor(n_estimators=180, learning_rate=0.08, max_depth=6, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    return model, X.columns.tolist(), top_locations, r2, mae, df


def get_comparable_properties(
    df: pd.DataFrame, location: str, property_type: str, bhk: int, area_sqft: float, top_n: int = 4
) -> pd.DataFrame:
    """Find top N similar unique properties in the selected locality (with fallback if sparse)."""
    loc_df = df[df["location_clean"] == location].copy()
    if len(loc_df) < top_n:
        loc_df = df.copy()

    loc_df = loc_df.drop_duplicates(subset=["title", "location", "area_insqft", "price(L)", "building_status"])
    target_bhk = bhk if property_type != "Plot" else 0
    loc_df["sim_score"] = (
        (loc_df["property_type"] != property_type).astype(int) * 10000
        + (loc_df["bhk"] - target_bhk).abs() * 500
        + (loc_df["area_insqft"] - area_sqft).abs()
    )
    comps = loc_df.sort_values("sim_score").head(top_n).copy()
    comps["rate_display"] = comps["rate_persqft"].fillna((comps["price(L)"] * 100000) / comps["area_insqft"]).round(0).astype(int)

    return pd.DataFrame({
        "Property": comps["title"].values,
        "Locality": comps["location"].values,
        "Area (Sq.Ft.)": comps["area_insqft"].astype(int).values,
        "Status": comps["building_status"].values,
        "Rate (Rs./Sq.Ft.)": comps["rate_display"].values,
        "Price (Lakhs)": comps["price(L)"].round(1).values,
    })


def get_locality_stats(df: pd.DataFrame, location: str, predicted_price: float) -> dict:
    """Compute summary market metrics for the chosen locality."""
    loc_df = df[df["location_clean"] == location]
    if loc_df.empty:
        loc_df = df

    avg_price = float(loc_df["price(L)"].mean())
    median_price = float(loc_df["price(L)"].median())
    avg_rate = float(((loc_df["price(L)"] * 100000) / loc_df["area_insqft"]).mean())
    diff_pct = ((predicted_price - avg_price) / avg_price) * 100 if avg_price else 0.0

    return {
        "count": int(len(loc_df)),
        "avg_price": avg_price,
        "median_price": median_price,
        "avg_rate": avg_rate,
        "diff_pct": diff_pct,
    }


def compute_investment_insights(price_lakhs: float, property_type: str) -> dict:
    """Calculate rental income, annual yield, EMI, and buyer affordability metrics."""
    yield_rate = RENTAL_YIELD_BY_TYPE.get(property_type, 0.035)
    annual_rent_lakhs = price_lakhs * yield_rate
    monthly_rent_inr = (annual_rent_lakhs * 100000) / 12.0

    # Standard 80% LTV, 8.5% p.a., 20-year tenure home loan EMI
    down_payment_lakhs = price_lakhs * 0.20
    loan_inr = price_lakhs * 0.80 * 100000
    monthly_rate = 0.085 / 12.0
    months = 240
    monthly_emi_inr = loan_inr * monthly_rate * ((1 + monthly_rate) ** months) / (((1 + monthly_rate) ** months) - 1)
    min_monthly_income_inr = monthly_emi_inr / 0.40  # 40% EMI-to-income ratio

    if price_lakhs < 60:
        tier = "Budget-Friendly"
        tier_note = "Ideal for first-time buyers; high rental demand and entry affordability."
    elif price_lakhs < 120:
        tier = "Mid-Segment"
        tier_note = "Balanced price-to-rent ratio; strong end-user and IT professional demand."
    elif price_lakhs < 250:
        tier = "Upper Mid-Segment"
        tier_note = "Premium residential bracket focused on spacious layouts and long-term appreciation."
    else:
        tier = "Luxury"
        tier_note = "High-net-worth segment driven primarily by capital appreciation and prime location."

    return {
        "yield_pct": round(yield_rate * 100.0, 2),
        "monthly_rent_inr": monthly_rent_inr,
        "annual_rent_lakhs": annual_rent_lakhs,
        "down_payment_lakhs": down_payment_lakhs,
        "monthly_emi_inr": monthly_emi_inr,
        "min_monthly_income_inr": min_monthly_income_inr,
        "tier": tier,
        "tier_note": tier_note,
    }


def generate_valuation_pdf(res: dict, comps_df: pd.DataFrame, invest: dict, loc_stats: dict, model_stats: dict) -> bytes:
    """Create a downloadable multi-section PDF property valuation report."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle("ReportTitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#1b4f72"), spaceAfter=4)
    subtitle_style = ParagraphStyle("ReportSub", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#5d6d7e"), spaceAfter=10)
    section_style = ParagraphStyle("SectionHdr", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#1f618d"), spaceBefore=10, spaceAfter=6)
    body_style = ParagraphStyle("BodyTxt", parent=styles["Normal"], fontSize=9.5, leading=13)

    prop_label = f"{res['bhk']} BHK {res['property_type']}" if res["property_type"] != "Plot" else "Residential Plot"
    generated_at = datetime.now().strftime("%d %b %Y, %I:%M %p")

    elements = [
        Paragraph("Hyderabad Real Estate Valuation Report", title_style),
        Paragraph(f"Generated on {generated_at} | Hyderabad Property Intelligence Platform", subtitle_style),
        HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#2b8cbe")),
        Spacer(1, 10),
    ]

    # 1. Property Details & Predicted Price
    elements.append(Paragraph("1. Property Details & Estimated Valuation", section_style))
    prop_data = [
        ["Locality", res["location"], "Predicted Price", format_inr_lakhs(res["price_lakhs"], use_rupee_symbol=False)],
        ["Property Type", prop_label, "Price per Sq. Ft.", f"Rs. {res['rate_calc']:,.0f} / sq. ft."],
        ["Total Area", f"{res['area_sqft']:,} sq. ft.", "Building Status", res["building_status"]],
    ]
    prop_table = Table(prop_data, colWidths=[1.35 * inch, 2.15 * inch, 1.4 * inch, 2.2 * inch])
    prop_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#ebf5fb")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#ebf5fb")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d6eaf8")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.extend([prop_table, Spacer(1, 8)])

    # 2. Comparable Properties
    elements.append(Paragraph(f"2. Comparable Properties in {res['location']}", section_style))
    comp_rows = [["Property", "Locality", "Area (Sq.Ft.)", "Status", "Rate (Rs./Sq.Ft.)", "Price (Lakhs)"]]
    for _, row in comps_df.iterrows():
        comp_rows.append([
            str(row["Property"])[:28],
            str(row["Locality"])[:18],
            f"{int(row['Area (Sq.Ft.)']):,}",
            str(row["Status"]),
            f"Rs. {int(row['Rate (Rs./Sq.Ft.)']):,}",
            f"Rs. {row['Price (Lakhs)']:.1f} L",
        ])
    comp_table = Table(comp_rows, colWidths=[1.75 * inch, 1.15 * inch, 0.9 * inch, 1.2 * inch, 1.1 * inch, 1.0 * inch])
    comp_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f618d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6f7")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d5dbdb")),
        ("ALIGN", (2, 1), (2, -1), "RIGHT"),
        ("ALIGN", (4, 1), (5, -1), "RIGHT"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    elements.extend([comp_table, Spacer(1, 8)])

    # 3. Locality Market Insights
    elements.append(Paragraph("3. Locality Market Insights", section_style))
    diff_word = "above" if loc_stats["diff_pct"] >= 0 else "below"
    loc_data = [
        ["Listings Analyzed", f"{loc_stats['count']} properties", "Avg. Locality Price", f"Rs. {loc_stats['avg_price']:.1f} Lakhs"],
        ["Median Locality Price", f"Rs. {loc_stats['median_price']:.1f} Lakhs", "Avg. Locality Rate", f"Rs. {loc_stats['avg_rate']:,.0f} / sq. ft."],
        ["Valuation Position", f"{abs(loc_stats['diff_pct']):.1f}% {diff_word} locality average", "Market Segment", invest["tier"]],
    ]
    loc_table = Table(loc_data, colWidths=[1.5 * inch, 2.0 * inch, 1.45 * inch, 2.15 * inch])
    loc_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f4f6f7")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f4f6f7")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d5dbdb")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.extend([loc_table, Spacer(1, 8)])

    # 4. Investment & Affordability Insights
    elements.append(Paragraph("4. Investment & Affordability Insights", section_style))
    inv_data = [
        ["Est. Monthly Rental", f"Rs. {invest['monthly_rent_inr']:,.0f} / month", "Annual Rental Yield", f"{invest['yield_pct']:.2f}% p.a."],
        ["Est. Yearly Rental Return", f"Rs. {invest['annual_rent_lakhs']:.2f} Lakhs / year", "Down Payment (20%)", f"Rs. {invest['down_payment_lakhs']:.1f} Lakhs"],
        ["Est. Monthly EMI (8.5%, 20y)", f"Rs. {invest['monthly_emi_inr']:,.0f} / month", "Min. Household Income", f"Rs. {invest['min_monthly_income_inr']:,.0f} / month"],
    ]
    inv_table = Table(inv_data, colWidths=[1.7 * inch, 1.8 * inch, 1.6 * inch, 2.0 * inch])
    inv_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eafaf1")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#eafaf1")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d5f5e3")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.extend([inv_table, Spacer(1, 6), Paragraph(f"<b>Affordability Note:</b> {invest['tier']} - {invest['tier_note']}", body_style), Spacer(1, 8)])

    # 5. Model Information
    elements.append(Paragraph("5. Model & Methodology Information", section_style))
    model_info_text = (
        f"<b>Algorithm:</b> {model_stats['algorithm']} | "
        f"<b>Training Dataset:</b> {model_stats['dataset_size']:,} cleaned Hyderabad listings | "
        f"<b>R2 Score:</b> {model_stats['r2'] * 100:.1f}% | "
        f"<b>Mean Absolute Error (MAE):</b> +/- Rs. {model_stats['mae']:.1f} Lakhs.<br/>"
        "<i>Note: Rental and EMI figures are estimates assuming standard Hyderabad residential yields and an 80% LTV home loan at 8.5% p.a. over 20 years.</i>"
    )
    elements.append(Paragraph(model_info_text, body_style))

    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


# --- App UI ---
st.title("🏡 Hyderabad Real Estate Price Prediction and Market Intelligence")
st.markdown("""
An end-to-end Machine Learning system trained on **3,600+ real Hyderabad property records**.
Predicts residential property valuations in **₹ Lakhs**, compares nearby listings, estimates rental yield & affordability, and exports a **PDF Valuation Report**.
""")
st.divider()

with st.spinner("Training XGBoost model on Hyderabad property records..."):
    model, feature_columns, top_locations, r2, mae, df_clean = load_and_train()

col_input, col_result = st.columns([1, 1], gap="large")

with col_input:
    st.subheader("📍 Enter Property Details")

    with st.form("valuation_form"):
        preferred = ["Gachibowli", "Kondapur", "Kukatpally", "Tellapur", "Manikonda", "Miyapur", "Kokapet", "Bachupally", "Chandanagar"]
        location_options = preferred + [l for l in top_locations if l not in preferred] + ["Other"]
        location = st.selectbox("Locality in Hyderabad", location_options)

        c1, c2 = st.columns(2)
        with c1:
            property_type = st.selectbox("Property Type", ["Apartment", "Villa", "Independent House", "Plot"])
            bhk = st.selectbox("Bedrooms (BHK)", [1, 2, 3, 4, 5, 6], index=1)
        with c2:
            building_status = st.selectbox("Status", ["Under Construction", "Ready to move", "New", "Resale"])
            area_sqft = st.number_input("Total Area (Square Feet)", min_value=300, max_value=12000, value=1500, step=50)

        predict_btn = st.form_submit_button("🔮 Calculate Property Valuation", type="primary", width="stretch")

with col_result:
    st.subheader("📊 Estimated Valuation and Market Insights")

    if predict_btn:
        input_row = pd.DataFrame([{
            "area_insqft": area_sqft,
            "bhk": bhk if property_type != "Plot" else 0,
            "property_type": property_type,
            "building_status": building_status,
            "location_clean": location if location in top_locations else "Other",
        }])

        input_encoded = pd.get_dummies(input_row)
        input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)

        price_predicted = max(8.0, float(model.predict(input_encoded)[0]))
        price_display = format_inr_lakhs(price_predicted, use_rupee_symbol=True)
        rate_calc = (price_predicted * 100000) / area_sqft

        st.session_state["last_prediction"] = {
            "price_lakhs": price_predicted,
            "price_display": price_display,
            "rate_calc": rate_calc,
            "location": location,
            "property_type": property_type,
            "bhk": bhk,
            "area_sqft": area_sqft,
            "building_status": building_status,
        }

    if "last_prediction" in st.session_state:
        res = st.session_state["last_prediction"]
        prop_label = f"{res['bhk']} BHK {res['property_type']}" if res["property_type"] != "Plot" else "Residential Plot"

        st.success(f"### Estimated Valuation:\n# **{res['price_display']}**")
        st.caption(
            f"Estimated Rate: **₹ {res['rate_calc']:,.0f} per sq. ft.** | "
            f"{res['location']} • {prop_label} ({res['area_sqft']:,} sq. ft.)"
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Model", "XGBoost Regressor")
        m2.metric("Model R² Score", f"{r2 * 100:.1f}%")
        m3.metric("Average Error (MAE)", f"± ₹{mae:.1f} Lakhs")

        st.divider()

        selected_loc = res["location"]
        st.write(f"##### 📈 Average Price in **{selected_loc}** vs Top IT Localities (₹ Lakhs)")
        compare_locs = list(set([selected_loc, "Gachibowli", "Kondapur", "Kukatpally", "Tellapur", "Manikonda", "Miyapur"]))
        avg_df = df_clean[df_clean["location_clean"].isin(compare_locs)].groupby("location_clean")["price(L)"].mean().reset_index()
        avg_df = avg_df.sort_values(by="price(L)", ascending=True)

        fig, ax = plt.subplots(figsize=(6, 3.2))
        bar_colors = ["#2b8cbe" if loc != selected_loc else "#e34a33" for loc in avg_df["location_clean"]]
        bars = ax.barh(avg_df["location_clean"], avg_df["price(L)"], color=bar_colors)
        ax.set_xlabel("Average Price (₹ in Lakhs)")
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"₹{w:.0f}L", va="center", fontsize=9)
        ax.set_xlim(0, max(avg_df["price(L)"]) + 20)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("👈 Select the property details on the left and click **🔮 Calculate Property Valuation** to see the estimated price, nearby comparisons, investment insights, and PDF report.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Model", "XGBoost Regressor")
        m2.metric("Model R² Score", f"{r2 * 100:.1f}%")
        m3.metric("Average Error (MAE)", f"± ₹{mae:.1f} Lakhs")

# --- Post-Prediction Sections: Nearby Comparison, Investment Insights, PDF Export ---
if "last_prediction" in st.session_state:
    res = st.session_state["last_prediction"]
    prop_label = f"{res['bhk']} BHK {res['property_type']}" if res["property_type"] != "Plot" else "Residential Plot"

    comps_df = get_comparable_properties(
        df_clean, res["location"], res["property_type"], res["bhk"], res["area_sqft"], top_n=4
    )
    loc_stats = get_locality_stats(df_clean, res["location"], res["price_lakhs"])
    invest = compute_investment_insights(res["price_lakhs"], res["property_type"])
    model_stats = {"algorithm": "XGBoost Regressor", "dataset_size": len(df_clean), "r2": r2, "mae": mae}

    # Feature 1: Nearby Property Comparison
    st.divider()
    st.subheader(f"🏘️ Nearby Property Comparison in {res['location']}")
    st.write(f"**Your Property:** {prop_label}, {res['area_sqft']:,} sq. ft. — Estimated at **{res['price_display']}**")

    comp_cols = st.columns(len(comps_df))
    for idx, (_, row) in enumerate(comps_df.iterrows()):
        delta_lakhs = row["Price (Lakhs)"] - res["price_lakhs"]
        with comp_cols[idx]:
            st.metric(
                label=f"Similar #{idx + 1}: {row['Property']}",
                value=f"₹ {row['Price (Lakhs)']:.1f} L",
                delta=f"{delta_lakhs:+.1f} L vs yours ({int(row['Area (Sq.Ft.)']):,} sq.ft.)",
                delta_color="off",
            )

    with st.expander("📋 View Full Comparable Properties Table", expanded=True):
        st.dataframe(comps_df, width="stretch", hide_index=True)

    # Feature 2: Investment Insights
    st.divider()
    st.subheader("💰 Investment & Affordability Insights")

    i1, i2, i3, i4 = st.columns(4)
    i1.metric("Estimated Monthly Rent", f"₹ {invest['monthly_rent_inr']:,.0f}")
    i2.metric("Annual Rental Yield", f"{invest['yield_pct']:.2f}%")
    i3.metric("Est. Yearly Rental Return", f"₹ {invest['annual_rent_lakhs']:.2f} Lakhs")
    i4.metric("Property Affordability", invest["tier"])

    a1, a2, a3 = st.columns(3)
    a1.info(f"**Down Payment (20%):** ₹ {invest['down_payment_lakhs']:.1f} Lakhs")
    a2.info(f"**Est. Monthly EMI (8.5%, 20 yrs):** ₹ {invest['monthly_emi_inr']:,.0f} / mo")
    a3.info(f"**Recommended Monthly Income:** ₹ {invest['min_monthly_income_inr']:,.0f}+")
    st.caption(f"💡 **Affordability Analysis:** {invest['tier_note']}")

    # Feature 3: Download Property Valuation Report
    st.divider()
    st.subheader("📄 Download Property Valuation Report")
    pdf_bytes = generate_valuation_pdf(res, comps_df, invest, loc_stats, model_stats)
    safe_loc = re.sub(r"[^A-Za-z0-9_-]+", "_", res["location"])
    st.download_button(
        label="⬇️ Download Full Property Valuation Report (PDF)",
        data=pdf_bytes,
        file_name=f"Hyderabad_Valuation_{safe_loc}.pdf",
        mime="application/pdf",
        type="primary",
    )

st.divider()
st.caption("Hyderabad Real Estate Machine Learning Platform • Built with Python, Pandas, Scikit-learn, XGBoost and Streamlit • Sindhu Bandari")
