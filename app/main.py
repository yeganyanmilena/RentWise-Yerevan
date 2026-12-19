
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))   # lets the app import `rentwise` and `app.views`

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
    return pd.read_csv(
        ROOT / "data" / "final_rentals.csv"
    )


@st.cache_resource
def load_model():
    return joblib.load(
        ROOT / "models" / "rentwise_model.joblib"
    )


@st.cache_data
def load_metrics():
    with open(
        ROOT / "docs" / "final_model_metrics.json"
    ) as file:
        return json.load(file)


@st.cache_data
def load_importance():
    return pd.read_csv(
        ROOT / "docs" / "feature_importance.csv"
    )


# The original (v1) pages need the dataset + Ridge model, which are git-ignored.
# If they are missing the app still starts and offers the v2 pages.
try:
    df = load_data()
    model = load_model()
    metrics = load_metrics()
    importance = load_importance()
    LEGACY_OK = True
except FileNotFoundError:
    LEGACY_OK = False

V2_PAGES = [
    "Fair-Price Check",
    "Price Index",
    "Review Queue",
    "Ontology Explorer",
]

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
    (["Price Estimator", "Market Analytics", "Methodology"]
     if LEGACY_OK else []) + V2_PAGES
)

st.sidebar.divider()


st.sidebar.caption(
    "French University of Armenia\n\n"
    "Project S5 | 2026–2027"
)

# ==========================================
# PRICE ESTIMATOR
# ==========================================

if page in V2_PAGES:

    from app.views import fair_price, ontology_explorer, price_index, review_queue

    {
        "Fair-Price Check": fair_price.render,
        "Price Index": price_index.render,
        "Review Queue": review_queue.render,
        "Ontology Explorer": ontology_explorer.render,
    }[page]()

elif page == "Price Estimator":

    st.title("Rental Price Estimator")

    st.write(
        "Estimate monthly apartment rent in Yerevan "
        "using a machine learning model."
    )


    st.divider()

    with st.form("prediction_form"):

        st.header("Apartment characteristics")

        locations = sorted(
            df["location"].unique().tolist()
        )

        location = st.selectbox(
            "Location",
            locations,
            index=locations.index("yerevan › arabkir"),
            format_func=lambda x: x.title()
        )

        location_count = int(
            (df["location"] == location).sum()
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
                sorted(df["construction_type"].unique()),
                format_func=lambda x: x.title()
            )

            renovation = st.selectbox(
                "Renovation",
                sorted(df["renovation"].unique()),
                format_func=lambda x: x.title()
            )

        with col3:

            balcony = st.selectbox(
                "Balcony",
                sorted(df["balcony"].unique()),
                format_func=lambda x: x.title()
            )

            furniture = st.selectbox(
                "Furniture",
                sorted(df["furniture"].unique()),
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
                        fig,
                        use_container_width=True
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
        "Explore historical rental housing listings "
        "across Yerevan."
    )

    st.caption(
        "Dataset period: November 2022 – January 2023"
    )

    st.subheader("Filters")

    col1, col2, col3 = st.columns(3)

    with col1:

        selected_rooms = st.multiselect(
            "Number of rooms",
            sorted(
                df["number_of_rooms"]
                .astype(int)
                .unique()
            )
        )

    with col2:

        selected_renovation = st.multiselect(
            "Renovation",
            sorted(df["renovation"].unique()),
            format_func=lambda x: x.title()
        )

    with col3:

        selected_location = st.multiselect(
            "Location",
            sorted(df["location"].unique()),
            format_func=lambda x: x.title()
        )

    filtered = df.copy()

    if selected_rooms:
        filtered = filtered[
            filtered["number_of_rooms"].isin(
                selected_rooms
            )
        ]

    if selected_renovation:
        filtered = filtered[
            filtered["renovation"].isin(
                selected_renovation
            )
        ]

    if selected_location:
        filtered = filtered[
            filtered["location"].isin(
                selected_location
            )
        ]

    if filtered.empty:

        st.warning(
            "No listings match the selected filters."
        )

    else:

        st.divider()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Historical listings",
            f"{len(filtered):,}"
        )

        c2.metric(
            "Average rent",
            f"{filtered['price'].mean():,.0f} AMD"
        )

        c3.metric(
            "Median rent",
            f"{filtered['price'].median():,.0f} AMD"
        )

        c4.metric(
            "Average area",
            f"{filtered['floor_area'].mean():.1f} m²"
        )

        st.divider()

        c1, c2 = st.columns(2)

        with c1:

            st.subheader("Rental price distribution")

            fig = px.histogram(
                filtered,
                x="price",
                nbins=60,
                labels={"price": "Monthly rent (AMD)"},
                color_discrete_sequence=["#2563EB"]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with c2:

            st.subheader("Floor area vs rental price")

            fig = px.scatter(
                filtered,
                x="floor_area",
                y="price",
                opacity=0.4,
                labels={
                    "floor_area": "Floor area (m²)",
                    "price": "Monthly rent (AMD)"
                },
                color_discrete_sequence=["#2563EB"]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        c1, c2 = st.columns(2)

        with c1:

            st.subheader("Rental price by rooms")

            fig = px.box(
                filtered,
                x="number_of_rooms",
                y="price",
                points=False,
                labels={
                    "number_of_rooms": "Rooms",
                    "price": "Monthly rent (AMD)"
                },
                color_discrete_sequence=["#2563EB"]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with c2:

            st.subheader("Rental price by renovation")

            renovation_stats = (
                filtered.groupby("renovation")["price"]
                .median()
                .sort_values()
                .reset_index()
            )

            fig = px.bar(
                renovation_stats,
                x="price",
                y="renovation",
                orientation="h",
                labels={
                    "price": "Median rent (AMD)",
                    "renovation": "Renovation"
                },
                color_discrete_sequence=["#2563EB"]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Rental prices by location")

        location_stats = (
            filtered.groupby("location")
            .agg(
                listings=("price", "count"),
                median_price=("price", "median"),
                average_price=("price", "mean")
            )
            .reset_index()
        )

        location_stats = location_stats[
            location_stats["listings"] >= 10
        ]

        location_stats = (
            location_stats
            .sort_values("listings", ascending=False)
            .head(15)
        )

        if not location_stats.empty:

            fig = px.bar(
                location_stats,
                x="median_price",
                y="location",
                orientation="h",
                hover_data=["listings", "average_price"],
                labels={
                    "median_price": "Median rent (AMD)",
                    "location": "Location"
                },
                color_discrete_sequence=["#2563EB"]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Up to 15 most represented locations "
                "with at least 10 matching listings."
            )

        else:

            st.info(
                "Insufficient observations for "
                "location-level comparison."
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
        f"Final dataset: {len(df):,} cleaned "
        "monthly rental observations in AMD."
    )

    st.subheader("Selected machine learning model")

    st.write(
        "Ridge Regression with regularization "
        "parameter alpha = 10."
    )

    st.write(
        "The model was selected using five-fold "
        "grouped cross-validation on the training set."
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

    st.subheader("Model comparison")

    comparison = pd.read_csv(
        ROOT / "docs" / "model_comparison.csv"
    )

    st.dataframe(
        comparison.round(4),
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Average five-fold grouped "
        "cross-validation results."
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
        fig,
        use_container_width=True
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
- Some locations have limited historical observations.
- Missing or inconsistent property characteristics may affect predictions.
- The evaluation holdout was previously inspected.
- Ridge Regression only marginally outperformed Linear Regression in cross-validation.
- The model does not establish a legally or economically definitive fair price.
    """)

    st.divider()

    st.caption(
        "RentWise Yerevan | UFAR | Project S5 | 2026–2027"
    )
