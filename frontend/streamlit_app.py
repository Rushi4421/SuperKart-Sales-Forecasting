import os
import requests
import pandas as pd
import streamlit as st
import plotly.express as px

# --------------------------------------------------
# Configuration
# --------------------------------------------------
API_URL = os.getenv("API_URL", "http://localhost:7860").rstrip("/")

FEATURES = [
    "Product_Weight",
    "Product_Sugar_Content",
    "Product_Allocated_Area",
    "Product_MRP",
    "Store_Size",
    "Store_Location_City_Type",
    "Store_Type",
    "Product_Id_char",
    "Store_Age_Years",
    "Product_Type_Category"
]

st.set_page_config(
    page_title="SuperKart | Sales Forecasting",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# Styling
# --------------------------------------------------
st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .hero {
        background: linear-gradient(120deg, #14213d, #2457a7);
        padding: 28px;
        border-radius: 14px;
        color: white;
        margin-bottom: 25px;
    }
    .hero h1 {
        color: white;
        margin-bottom: 5px;
    }
    .hero p {
        color: #dbeafe;
        margin-bottom: 0;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e5eaf2;
        padding: 15px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Header
# --------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>📊 SuperKart Analytics</h1>
    <p>Intelligent Retail Sales Forecasting | Random Forest ML Model</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# API status
# --------------------------------------------------
with st.sidebar:
    st.title("SuperKart")
    st.caption("Sales Forecasting Platform")
    st.divider()

    st.subheader("Backend Connection")

    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.ok and response.json().get("status") == "ok":
            st.success("Flask API Connected")
        else:
            st.error("API returned an unexpected response")
    except requests.RequestException:
        st.error("Flask API is unreachable")

    st.caption(f"API: {API_URL}")
    st.divider()
    st.caption("Powered by Flask, Streamlit and Random Forest")

# --------------------------------------------------
# Navigation
# --------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "🎯 Single Prediction",
    "📁 Bulk Prediction",
    "📈 Sales Analytics"
])

# --------------------------------------------------
# TAB 1: Single Prediction
# --------------------------------------------------
with tab1:
    st.header("Individual Product Sales Prediction")
    st.write(
        "Enter product and store characteristics to estimate product sales."
    )

    with st.form("single_prediction_form"):
        st.subheader("Product Information")

        col1, col2 = st.columns(2)

        with col1:
            product_weight = st.number_input(
                "Product Weight",
                min_value=0.0,
                value=12.5,
                step=0.1
            )

            sugar_content = st.text_input(
                "Product Sugar Content",
                value="Low Sugar"
            )

            allocated_area = st.number_input(
                "Product Allocated Area",
                min_value=0.0,
                value=0.05,
                step=0.01,
                format="%.3f"
            )

            product_mrp = st.number_input(
                "Product MRP",
                min_value=0.0,
                value=150.0,
                step=1.0
            )

            product_id_char = st.text_input(
                "Product ID Category",
                value="FD"
            )

        with col2:
            store_size = st.text_input(
                "Store Size",
                value="Medium"
            )

            city_type = st.text_input(
                "Store Location City Type",
                value="Tier 2"
            )

            store_type = st.text_input(
                "Store Type",
                value="Supermarket Type1"
            )

            store_age = st.number_input(
                "Store Age (Years)",
                min_value=0,
                value=10,
                step=1
            )

            product_category = st.text_input(
                "Product Type Category",
                value="Food"
            )

        submitted = st.form_submit_button(
            "Predict Sales",
            type="primary",
            use_container_width=True
        )

    if submitted:
        payload = {
            "Product_Weight": product_weight,
            "Product_Sugar_Content": sugar_content,
            "Product_Allocated_Area": allocated_area,
            "Product_MRP": product_mrp,
            "Store_Size": store_size,
            "Store_Location_City_Type": city_type,
            "Store_Type": store_type,
            "Product_Id_char": product_id_char,
            "Store_Age_Years": store_age,
            "Product_Type_Category": product_category
        }

        try:
            with st.spinner("Generating sales prediction..."):
                response = requests.post(
                    f"{API_URL}/v1/predict",
                    json=payload,
                    timeout=30
                )

            if response.ok:
                prediction = response.json()["predicted_sales"]

                st.success("Prediction generated successfully!")

                st.metric(
                    "Predicted Product Sales",
                    f"{prediction:,.2f}"
                )

                st.caption(
                    "This estimate is generated by your trained "
                    "Random Forest model."
                )

            else:
                try:
                    error = response.json()
                except ValueError:
                    error = response.text

                st.error(f"Prediction failed: {error}")

        except requests.RequestException as e:
            st.error(f"Could not connect to Flask API: {e}")

# --------------------------------------------------
# TAB 2: Bulk Prediction
# --------------------------------------------------
with tab2:
    st.header("Bulk Sales Prediction")
    st.write(
        "Upload a CSV containing multiple products and receive "
        "predictions for every row."
    )

    template = pd.DataFrame(columns=FEATURES)

    st.download_button(
        "⬇ Download CSV Template",
        data=template.to_csv(index=False),
        file_name="superkart_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload your product CSV",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Data")
            st.write(f"Total records: **{len(input_df):,}**")
            st.dataframe(input_df.head(10), use_container_width=True)

            missing = [c for c in FEATURES if c not in input_df.columns]

            if missing:
                st.error(
                    "Your CSV is missing these required columns: "
                    + ", ".join(missing)
                )

            elif len(input_df) == 0:
                st.warning("The uploaded CSV contains no records.")

            else:
                if st.button(
                    "Generate Bulk Predictions",
                    type="primary",
                    use_container_width=True
                ):
                    with st.spinner(
                        f"Predicting sales for {len(input_df):,} records..."
                    ):
                        response = requests.post(
                            f"{API_URL}/v1/predictbatch",
                            files={
                                "file": (
                                    uploaded_file.name,
                                    uploaded_file.getvalue(),
                                    "text/csv"
                                )
                            },
                            timeout=120
                        )

                    if response.ok:
                        predictions = response.json()["predictions"]

                        if len(predictions) != len(input_df):
                            st.error(
                                "Prediction count does not match CSV row count."
                            )
                        else:
                            result_df = input_df.copy()
                            result_df["Predicted_Sales"] = predictions

                            st.session_state["bulk_results"] = result_df

                    else:
                        try:
                            error = response.json()
                        except ValueError:
                            error = response.text

                        st.error(f"Batch prediction failed: {error}")

        except Exception as e:
            st.error(f"Unable to read CSV: {e}")

    if "bulk_results" in st.session_state:
        result_df = st.session_state["bulk_results"]

        st.divider()
        st.subheader("Prediction Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Products", f"{len(result_df):,}")
        col2.metric(
            "Total Predicted Sales",
            f"{result_df['Predicted_Sales'].sum():,.2f}"
        )
        col3.metric(
            "Average Predicted Sales",
            f"{result_df['Predicted_Sales'].mean():,.2f}"
        )

        st.dataframe(result_df, use_container_width=True)

        st.download_button(
            "⬇ Download Predictions CSV",
            data=result_df.to_csv(index=False).encode("utf-8"),
            file_name="superkart_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )

# --------------------------------------------------
# TAB 3: Sales Analytics
# --------------------------------------------------
with tab3:
    st.header("Sales Analytics")
    st.write(
        "Explore the distribution and summary of model-generated predictions."
    )

    if "bulk_results" not in st.session_state:
        st.info(
            "Generate a bulk prediction first to unlock sales analytics."
        )

    else:
        result_df = st.session_state["bulk_results"]

        total_sales = result_df["Predicted_Sales"].sum()
        average_sales = result_df["Predicted_Sales"].mean()
        highest_sales = result_df["Predicted_Sales"].max()
        total_products = len(result_df)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Products", f"{total_products:,}")
        c2.metric("Total Sales", f"{total_sales:,.2f}")
        c3.metric("Average Sales", f"{average_sales:,.2f}")
        c4.metric("Highest Prediction", f"{highest_sales:,.2f}")

        st.divider()

        chart1, chart2 = st.columns(2)

        with chart1:
            fig = px.histogram(
                result_df,
                x="Predicted_Sales",
                nbins=20,
                title="Distribution of Predicted Sales",
                labels={"Predicted_Sales": "Predicted Sales"}
            )
            st.plotly_chart(fig, use_container_width=True)

        with chart2:
            if "Product_Type_Category" in result_df.columns:
                category_sales = (
                    result_df.groupby("Product_Type_Category")
                    ["Predicted_Sales"]
                    .sum()
                    .reset_index()
                )

                fig = px.bar(
                    category_sales,
                    x="Product_Type_Category",
                    y="Predicted_Sales",
                    title="Predicted Sales by Product Category"
                )
                st.plotly_chart(fig, use_container_width=True)

        st.subheader("Top 10 Products by Predicted Sales")

        top_products = result_df.nlargest(
            min(10, len(result_df)),
            "Predicted_Sales"
        )

        st.dataframe(top_products, use_container_width=True)

st.divider()

st.caption(
    "SuperKart Sales Forecasting | Machine Learning Deployment Project"
)
