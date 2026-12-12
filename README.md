# RentWise Yerevan

## Algorithmic Rental Housing Market Fair-Price Estimator

**French University of Armenia (UFAR)**  
Faculty of Informatics and Mathematics  
Project S5 | Academic Year 2026–2027

## 1. Project Overview

RentWise Yerevan is a machine learning application designed to estimate historical monthly apartment rental asking prices and analyze the rental housing market in Yerevan, Armenia.

The application combines data preprocessing, statistical analysis, machine learning, interactive visualization, and software testing within a unified platform.

Its objective is to improve rental market transparency by providing data-driven price estimates based on apartment characteristics.

## 2. Main Features

- Machine learning-based rental price estimation.
- Comparison between estimated and advertised rental prices.
- Interactive rental market analytics.
- Apartment location and property characteristics analysis.
- Comparison of multiple machine learning algorithms.
- Feature importance analysis.
- Input validation and error handling.
- Accessibility-oriented user interface.
- Automated software testing.

## 3. Dataset

The project uses the Real Estate Data Armenia dataset, originally collected from List.am and available through Kaggle.

Dataset source:
https://www.kaggle.com/datasets/molchoun/real-estate-data-armenia

The final dataset contains 13,218 cleaned monthly apartment rental observations.

- Geographic scope: Yerevan, Armenia.
- Period: November 2022 – January 2023.
- Currency: Armenian dram (AMD).
- Rental duration: Monthly.
- Prediction target: Advertised monthly rental price.
- Number of predictive features: 13.

The original dataset is not distributed through this repository. Users must obtain it from the original source and respect its applicable licensing conditions.

## 4. Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Matplotlib
- Seaborn
- Joblib
- Pytest
- Git and GitHub

## 5. Machine Learning Methodology

The following regression algorithms were evaluated:

- Linear Regression
- Ridge Regression
- Random Forest
- Gradient Boosting
- Extra Trees

A median baseline was also used during initial evaluation.

Model selection was performed using five-fold grouped cross-validation on the training dataset.

Ridge Regression with a regularization parameter of alpha = 10 was selected based on its cross-validation performance.

### Cross-Validation Results

| Model | MAE (AMD) | RMSE (AMD) | R² |
|---|---:|---:|---:|
| Ridge Regression | 79,230 | 125,678 | 0.4150 |
| Linear Regression | 79,324 | 125,848 | 0.4133 |
| Random Forest | 79,678 | 129,217 | 0.3821 |
| Gradient Boosting | 79,687 | 130,219 | 0.3688 |
| Extra Trees | 80,259 | 131,218 | 0.3635 |

### Final Holdout Evaluation

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 78,636 AMD |
| Root Mean Squared Error (RMSE) | 107,801 AMD |
| R² Score | 0.4488 |

The model explains approximately 44.88% of the observed rental price variance in the evaluation holdout.

## 6. Feature Importance

Permutation importance analysis identified the following leading predictive characteristics:

1. Floor area
2. Renovation
3. Location
4. Construction type
5. Balcony

Feature importance represents predictive usefulness rather than causal relationships.

## 7. Project Structure

```
RentWise-Yerevan/
├── .streamlit/
│   └── config.toml
├── analysis/
│   └── statistical_analysis.py
├── app/
│   └── main.py
├── data/
├── docs/
│   ├── figures/
│   ├── feature_importance.csv
│   ├── final_model_metrics.json
│   └── model_comparison.csv
├── models/
│   ├── train_models.py
│   ├── optimize_models.py
│   ├── final_model.py
│   └── feature_importance.py
├── preprocessing/
│   ├── inspect_data.py
│   ├── clean_data.py
│   ├── inspect_features.py
│   ├── prepare_features.py
│   ├── inspect_locations.py
│   ├── validate_locations.py
│   └── finalize_data.py
├── tests/
│   ├── test_data.py
│   ├── test_model.py
│   └── test_app.py
├── visualizations/
│   └── generate_charts.py
├── .gitignore
├── README.md
└── requirements.txt
```

## 8. Installation and Execution

### Clone the repository

Repository access is required.

```bash
git clone https://github.com/yeganyanmilena/RentWise-Yerevan.git
cd RentWise-Yerevan
```

### Create a virtual environment

```bash
python3 -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Prepare the dataset

Download `apartments_for_rent.csv` from Kaggle and place it inside the `data/` directory.

Execute the preprocessing pipeline:

```bash
python preprocessing/clean_data.py
python preprocessing/prepare_features.py
python preprocessing/finalize_data.py
```

### Generate statistical analysis and visualizations

```bash
python analysis/statistical_analysis.py
python visualizations/generate_charts.py
```

### Train and evaluate the models

```bash
python models/train_models.py
python models/optimize_models.py
python models/final_model.py
python models/feature_importance.py
```

### Launch the application

```bash
python -m streamlit run app/main.py
```

Open the following address in a web browser:

http://localhost:8501

## 9. User Guide

### Price Estimator

Enter the apartment's location, floor area, number of rooms, construction type, renovation status, and other property characteristics.

Optionally, enter an advertised monthly rental price.

Click **Estimate Rental Price** to obtain the estimated historical rental price and, when applicable, a comparison with the advertised price.

### Market Analytics

Explore interactive visualizations and statistical information about the historical rental housing market.

### Methodology

Review the dataset description, selected machine learning model, evaluation metrics, model comparison, feature importance, and project limitations.

## 10. Software Testing

The project includes 28 automated tests.

| Test Category | Tests | Status |
|---|---:|---|
| Data validation | 11 | Passed |
| Machine learning model | 10 | Passed |
| Application functionality | 7 | Passed |
| Total | 28 | Passed |

Run the complete test suite after generating the required dataset and model artifacts:

```bash
python -m pytest tests/ -v
```

## 11. Accessibility

Accessibility was evaluated using Google Chrome Lighthouse and manual keyboard navigation.

Implemented improvements include:

- Improved text contrast.
- Sequential heading hierarchy.
- Descriptive input labels.
- Keyboard navigation.
- Explicit validation messages.
- Clearly labeled application sections.

The Lighthouse accessibility score for the audited Price Estimator page improved from 81 to 88.

Remaining automated audit findings concern ARIA attributes and accessible names of certain Streamlit-generated interface controls.

The application does not claim full ADA or WCAG compliance.

## 12. Limitations

- The dataset represents historical rental listings from 2022–2023.
- Predictions do not represent current rental market prices.
- Advertised prices may differ from actual agreed rental prices.
- Only monthly listings priced in AMD were retained.
- Some locations have limited historical observations.
- Geographic validation relies on textual address information.
- Missing or inconsistent property characteristics may affect predictions.
- The evaluation holdout was previously inspected.
- Ridge Regression only marginally outperformed Linear Regression in cross-validation.
- The model does not establish a legally or economically definitive fair price.

## 13. Future Improvements

- Integration of recent rental market data.
- Currency normalization.
- Improved geographic identification.
- Geospatial visualization.
- Additional property characteristics.
- Improved prediction accuracy.
- Independent external model validation.
- Further accessibility improvements.
- Online application deployment.

## 14. Project Team

- Milena Yeganyan
- Elen Yeghiazaryan
- Lia Sargsyan
- Melanya Martirosyan

French University of Armenia  
Faculty of Informatics and Mathematics  
Academic Year 2026–2027

## 15. Disclaimer

RentWise Yerevan is an academic research prototype developed for educational purposes. Its predictions should not be interpreted as professional property valuations or definitive financial recommendations.