# RentWise Yerevan — Machine Learning Workflow

## Workflow Overview

The machine learning pipeline estimates historical monthly
rental asking prices using 13 predictive features.

```mermaid
flowchart TD
    A["Final Dataset: 13,218 Observations"]
    B["Feature and Target Separation"]
    C["Grouped Train-Test Split"]
    D["Training Set: 10,567 Records"]
    E["Test Set: 2,651 Records"]
    F["Feature Preprocessing"]
    G["Five-Fold Grouped Cross-Validation"]

    A --> B --> C
    C --> D
    C --> E
    D --> F --> G

    G --> H["Linear Regression"]
    G --> I["Ridge Regression"]
    G --> J["Random Forest"]
    G --> K["Gradient Boosting"]
    G --> L["Extra Trees"]

    H --> M["Model Comparison"]
    I --> M
    J --> M
    K --> M
    L --> M

    M --> N["Selected Model: Ridge Regression"]
    N --> O["Final Model Training"]
    D --> O
    O --> P["Holdout Evaluation"]
    E --> P

    P --> Q["MAE: 78,636 AMD"]
    P --> R["RMSE: 107,801 AMD"]
    P --> S["R2: 0.4488"]
    P --> T["Permutation Importance"]

    O --> U["Model Serialization: Joblib"]
    U --> V["Streamlit Application"]

    classDef data fill:#DBEAFE,stroke:#2563EB,color:#172554
    classDef process fill:#F1F5F9,stroke:#64748B,color:#0F172A
    classDef result fill:#DCFCE7,stroke:#16A34A,color:#14532D

    class A,B,C,D,E data
    class F,G,H,I,J,K,L,M,O,P process
    class N,Q,R,S,T,U,V result
```

## Selected Model

- Algorithm: Ridge Regression
- Regularization parameter: Alpha = 10
- Predictive features: 13
- Training observations: 10,567
- Testing observations: 2,651
- Cross-validation folds: 5
- Random state: 42

## Feature Preprocessing

- StandardScaler for numerical features.
- OneHotEncoder for categorical features.
- Infrequent category grouping.
- Scikit-learn Pipeline integration.

Preprocessing is fitted within each cross-validation
training fold to reduce data leakage.

## Evaluation Metrics

- MAE: 78,635.79 AMD
- RMSE: 107,800.87 AMD
- R2: 0.4488
- Median absolute error: 60,415.28 AMD

## Model Interpretation

Permutation importance identified floor area,
renovation, and location as the three most
influential predictive features.

## Limitations

The evaluation holdout was previously inspected.

Ridge Regression only marginally outperformed
Linear Regression during cross-validation.

The model estimates historical advertised rents,
not current market prices.