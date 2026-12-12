# RentWise Yerevan — System Architecture

## Architecture Overview

RentWise Yerevan follows a modular architecture that separates
data preprocessing, statistical analysis, machine learning,
application functionality, and software testing.

```mermaid
flowchart TD
    A["Data Source: Kaggle / List.am"]
    B["Raw Rental Dataset"]
    C["Data Cleaning"]
    D["Feature Preparation"]
    E["Geographic Validation"]
    F["Final Dataset: 13,218 Observations"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F

    F --> G["Statistical Analysis"]
    F --> H["Machine Learning Pipeline"]

    G --> I["Charts and Market Statistics"]

    H --> J["Grouped Cross-Validation"]
    J --> K["Model Selection"]
    K --> L["Ridge Regression: Alpha = 10"]
    L --> M["Saved Model"]
    L --> N["Evaluation and Feature Importance"]

    M --> O["Streamlit Application"]
    F --> O
    I --> O
    N --> O

    O --> P["Price Estimator"]
    O --> Q["Market Analytics"]
    O --> R["About and Methodology"]

    S["Automated Software Testing"]
    S -.-> F
    S -.-> M
    S -.-> O

    classDef source fill:#DBEAFE,stroke:#2563EB,color:#172554
    classDef process fill:#F1F5F9,stroke:#64748B,color:#0F172A
    classDef model fill:#DCFCE7,stroke:#16A34A,color:#14532D
    classDef app fill:#EDE9FE,stroke:#7C3AED,color:#3B0764

    class A,B source
    class C,D,E,F,G,I,S process
    class H,J,K,L,M,N model
    class O,P,Q,R app
```

## Architectural Components

### Data Layer
Responsible for dataset acquisition, cleaning, feature
preparation, and geographic validation.

### Analytical Layer
Responsible for descriptive statistics, correlation analysis,
and rental market visualizations.

### Machine Learning Layer
Responsible for model training, grouped cross-validation,
model selection, evaluation, and feature importance analysis.

### Application Layer
Provides an interactive Streamlit interface for rental price
estimation, market analytics, and methodology exploration.

### Testing Layer
Validates dataset integrity, model behavior, and application
functionality through 28 automated tests.

## Design Principles

- Modular architecture
- Separation of concerns
- Reproducibility
- Maintainability
- Accessibility
- Transparent model evaluation