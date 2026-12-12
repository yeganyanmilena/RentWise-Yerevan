
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RentWise Yerevan",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# LOAD DATA AND MODEL
# ==========================================

@st.cache_data
def load_data():
    with open(
        ROOT / "data" / "deployment_summary.json"
    ) as file:
        return json.load(file)


@st.cache_resource
def load_model():
    return joblib.load(
        ROOT / "models" / "deployment_model.joblib"
    )


@st.cache_data
def load_metrics():
    with open(
        ROOT / "docs" / "deployment_model_metrics.json"
    ) as file:
        return json.load(file)


@st.cache_data
def load_importance():
    return pd.read_csv(
        ROOT / "docs" / "deployment_feature_importance.csv"
    )


summary = load_data()
model = load_model()
metrics = load_metrics()
importance = load_importance()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🏠 RentWise Yerevan")

st.sidebar.caption(
    "Algorithmic Rental Housing Market "
    "Fair-Price Estimator"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Price Estimator",
        "Market Analytics",
        "Methodology"
    ]
)

st.sidebar.divider()


st.sidebar.caption(
    "French University of Armenia\n\n"
    "Project S5 | 2026–2027"
)

# ==========================================
# PRICE ESTIMATOR
# ==========================================

if page == "Price Estimator":

    st.title("Rental Price Estimator")

    st.write(
        "Estimate monthly apartment rent in Yerevan "
        "using a machine learning model."
    )


    st.divider()

    with st.form("prediction_form"):

        st.header("Apartment characteristics")

        locations = sorted(
            summary["options"]["location"]
        )

        location = st.selectbox(
            "Location",
            locations,
            index=locations.index("arabkir"),
            format_func=lambda x: x.title()
        )

        location_count = int(
            summary["location_counts"].get(location, 0)
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            floor_area = st.number_input(
                "Floor area (m²)",
                min_value=13.0,
                max_value=500.0,
                value=65.0,
                step=1.0
            )

            number_of_rooms = st.number_input(
                "Number of rooms",
                min_value=1,
                max_value=8,
                value=2
            )

            number_of_bathrooms = st.number_input(
                "Number of bathrooms",
                min_value=1,
                max_value=3,
                value=1
            )

            ceiling_height = st.number_input(
                "Ceiling height (m)",
                min_value=2.5,
                max_value=3.5,
                value=2.8,
                step=0.05
            )

        with col2:

            floors_in_the_building = st.number_input(
                "Total floors in building",
                min_value=1,
                max_value=24,
                value=8
            )

            floor = st.number_input(
                "Apartment floor",
                min_value=1,
                max_value=19,
                value=4
            )

            construction_type = st.selectbox(
                "Construction type",
                sorted(summary["options"]["construction_type"]),
                format_func=lambda x: x.title()
            )

            renovation = st.selectbox(
                "Renovation",
                sorted(summary["options"]["renovation"]),
                format_func=lambda x: x.title()
            )

        with col3:

            balcony = st.selectbox(
                "Balcony",
                sorted(summary["options"]["balcony"]),
                format_func=lambda x: x.title()
            )

            furniture = st.selectbox(
                "Furniture",
                sorted(summary["options"]["furniture"]),
                format_func=lambda x: x.title()
            )

            new_construction = st.selectbox(
                "New construction",
                ["No", "Yes"]
            )

            elevator = st.selectbox(
                "Elevator",
                ["Yes", "No"]
            )

        st.divider()

        advertised_price = st.number_input(
            "Advertised monthly rent (AMD, optional)",
            min_value=0,
            max_value=10000000,
            value=0,
            step=10000,
            help="Enter 0 to skip price comparison."
        )

        submitted = st.form_submit_button(
            "Estimate Rental Price",
            type="primary",
            width="stretch"
        )

    if submitted:

        if floor > floors_in_the_building:

            st.error(
                "Apartment floor cannot exceed "
                "the total number of building floors."
            )

        else:

            input_data = pd.DataFrame([{
                "floor_area": floor_area,
                "number_of_rooms": number_of_rooms,
                "number_of_bathrooms": number_of_bathrooms,
                "floor": floor,
                "floors_in_the_building": floors_in_the_building,
                "ceiling_height": ceiling_height,
                "new_construction": float(
                    new_construction == "Yes"
                ),
                "elevator": float(
                    elevator == "Yes"
                ),
                "construction_type": construction_type,
                "balcony": balcony,
                "furniture": furniture,
                "renovation": renovation,
                "location": location
            }])

            input_data = input_data[
                list(model.feature_names_in_)
            ]

            prediction = float(
                model.predict(input_data)[0]
            )

            if not np.isfinite(prediction) or prediction <= 0:

                st.error(
                    "The model could not produce a "
                    "meaningful positive rental estimate "
                    "for these characteristics."
                )

            else:

                st.divider()
                st.subheader("Estimation results")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Estimated monthly rent",
                    f"{prediction:,.0f} AMD"
                )

                col2.metric(
                    "Estimated rent per m²",
                    f"{prediction / floor_area:,.0f} AMD"
                )

                col3.metric(
                    "Historical listings at location",
                    f"{location_count:,}"
                )

                if location_count < 10:
                    st.warning(
                        "Limited historical observations "
                        "for this location. The location "
                        "effect may be grouped with other "
                        "rare locations during training."
                    )

                st.info(
                    f"Average absolute model error: "
                    f"{metrics['mae']:,.0f} AMD. "
                    "This is an overall test-set metric, "
                    "not a guaranteed prediction interval."
                )

                if advertised_price > 0:

                    difference = (
                        advertised_price - prediction
                    )

                    percentage = (
                        difference / prediction
                    ) * 100

                    st.subheader("Price comparison")

                    c1, c2 = st.columns(2)

                    c1.metric(
                        "Advertised rent",
                        f"{advertised_price:,.0f} AMD"
                    )

                    c2.metric(
                        "Difference from estimate",
                        f"{difference:+,.0f} AMD",
                        delta=f"{percentage:+.1f}%",
                        delta_color="off"
                    )

                    comparison = pd.DataFrame({
                        "Price type": [
                            "Historical estimate",
                            "Advertised rent"
                        ],
                        "Monthly rent (AMD)": [
                            prediction,
                            advertised_price
                        ]
                    })

                    fig = px.bar(
                        comparison,
                        x="Price type",
                        y="Monthly rent (AMD)",
                        color="Price type",
                        text_auto=".3s",
                        color_discrete_sequence=[
                            "#2563EB",
                            "#94A3B8"
                        ]
                    )

                    fig.update_layout(
                        showlegend=False
                    )

                    st.plotly_chart(
                        fig
                    )

                    if abs(difference) <= metrics["mae"]:

                        st.info(
                            "The advertised price is within "
                            "one average model error of "
                            "the historical estimate."
                        )

                    elif difference > 0:

                        st.warning(
                            "The advertised price is above "
                            "the historical estimate by "
                            "more than the average model error."
                        )

                    else:

                        st.info(
                            "The advertised price is below "
                            "the historical estimate by "
                            "more than the average model error."
                        )

                    st.caption(
                        "This comparison is descriptive. "
                        "It does not establish whether "
                        "a current listing is fairly priced."
                    )

# ==========================================
# MARKET ANALYTICS
# ==========================================

elif page == "Market Analytics":

    st.title("Rental Market Analytics")

    st.write(
        "Explore aggregated historical rental "
        "market statistics across Yerevan."
    )

    st.caption(
        "Dataset period: November 2022 – January 2023"
    )

    st.info(
        "The online version displays aggregated "
        "statistics instead of individual listings."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Historical listings",
        f"{summary['total_records']:,}"
    )

    c2.metric(
        "Average rent",
        f"{summary['average_rent']:,.0f} AMD"
    )

    c3.metric(
        "Median rent",
        f"{summary['median_rent']:,.0f} AMD"
    )

    c4.metric(
        "Average area",
        f"{summary['average_area']:.1f} m²"
    )

    st.divider()

    def aggregate(column):
        keys = {
            "number_of_rooms": "rooms_statistics",
            "renovation": "renovation_statistics",
            "location": "location_statistics"
        }

        return pd.DataFrame(summary[keys[column]])

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Rental price distribution")

        distribution = pd.DataFrame(
            summary["price_distribution"]
        )

        fig = px.bar(
            distribution,
            x="price_band",
            y="listings",
            labels={
                "price_band": "Rent band (AMD)",
                "listings": "Listings"
            }
        )

        st.plotly_chart(fig)

    with c2:

        st.subheader("Floor area vs rental price")

        area_stats = pd.DataFrame(
            summary["area_statistics"]
        )

        fig = px.line(
            area_stats,
            x="area_band",
            y="average_price",
            markers=True,
            labels={
                "area_band": "Floor area band (m²)",
                "average_price": "Average rent (AMD)"
            }
        )

        st.plotly_chart(fig)

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Rental price by rooms")

        fig = px.bar(
            aggregate("number_of_rooms"),
            x="number_of_rooms",
            y="median_price",
            labels={
                "number_of_rooms": "Rooms",
                "median_price": "Median rent (AMD)"
            }
        )

        st.plotly_chart(fig)

    with c2:

        st.subheader("Rental price by renovation")

        fig = px.bar(
            aggregate("renovation"),
            x="median_price",
            y="renovation",
            orientation="h",
            labels={
                "median_price": "Median rent (AMD)",
                "renovation": "Renovation"
            }
        )

        st.plotly_chart(fig)

    st.subheader("Rental prices by district")

    location_stats = aggregate("location")

    location_stats = location_stats[
        location_stats["location"] != "unknown"
    ]

    fig = px.bar(
        location_stats.sort_values("median_price"),
        x="median_price",
        y="location",
        orientation="h",
        labels={
            "median_price": "Median rent (AMD)",
            "location": "District"
        }
    )

    st.plotly_chart(fig)

    st.caption(
        "Only groups containing at least 10 historical "
        "observations are displayed."
    )


# ==========================================
# METHODOLOGY
# ==========================================

elif page == "Methodology":

    st.title("About & Methodology")

    st.subheader("Project overview")

    st.write(
        "RentWise Yerevan is an academic machine "
        "learning project designed to estimate "
        "historical apartment rental asking prices "
        "and analyze the Yerevan rental housing market."
    )

    st.subheader("Dataset")

    st.write(
        "Source: Real Estate Data Armenia, "
        "available through Kaggle and originally "
        "collected from List.am."
    )

    st.markdown(
        "[View original dataset]"
        "(https://www.kaggle.com/datasets/"
        "molchoun/real-estate-data-armenia)"
    )

    st.write(
        f"Final dataset: {summary['total_records']:,} cleaned "
        "monthly rental observations in AMD."
    )

    st.subheader("Selected machine learning model")

    st.write(
        "Ridge Regression with regularization "
        "parameter alpha = 10."
    )

    st.write(
        "Ridge Regression was selected during the original "
        "research phase using grouped cross-validation. "
        "The deployment model was retrained using "
        "district-level location information."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "MAE",
        f"{metrics['mae']:,.0f} AMD"
    )

    c2.metric(
        "RMSE",
        f"{metrics['rmse']:,.0f} AMD"
    )

    c3.metric(
        "R²",
        f"{metrics['r2']:.4f}"
    )

    st.subheader("Original research model comparison")

    comparison = pd.read_csv(
        ROOT / "docs" / "model_comparison.csv"
    )

    st.dataframe(
        comparison.round(4),
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Original research results from five-fold grouped "
        "cross-validation. These are not deployment "
        "model evaluation results."
    )

    st.subheader("Feature importance")

    plot_data = importance.copy()

    plot_data["Feature"] = (
        plot_data["Feature"]
        .str.replace("_", " ")
        .str.title()
    )

    fig = px.bar(
        plot_data.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        error_x="Standard_Deviation",
        labels={
            "Importance": "Increase in MAE (AMD)"
        },
        color_discrete_sequence=["#2563EB"]
    )

    st.plotly_chart(
        fig
    )

    st.caption(
        "Permutation importance measures predictive "
        "usefulness rather than causal relationships."
    )

    st.subheader("Limitations")

    st.markdown("""
- The dataset covers November 2022 to January 2023.
- Predictions do not represent current rental prices.
- Advertised rents may differ from actual agreed rents.
- Only monthly listings priced in AMD were retained.
- Detailed addresses are replaced with district-level information.
- Most observations have an unknown district.
- Reduced geographical detail decreases predictive accuracy.
- Missing or inconsistent property characteristics may affect predictions.
- The evaluation holdout was previously inspected.
- In the original research, Ridge Regression only marginally outperformed Linear Regression in cross-validation.
- The model does not establish a legally or economically definitive fair price.
    """)

    st.divider()

    st.caption(
        "RentWise Yerevan | UFAR | Project S5 | 2026–2027"
    )
