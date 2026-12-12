# RentWise Yerevan — Data Preprocessing Pipeline

## Pipeline Overview

The preprocessing pipeline transforms raw rental listings
into a structured dataset suitable for statistical analysis
and machine learning.

```mermaid
flowchart TD
    A["Raw Dataset: apartments_for_rent.csv"]
    B["Dataset Inspection"]
    C["Exact Duplicate Removal"]
    D["Regional Filtering"]
    E["Monthly Rental Filtering"]
    F["AMD Currency Filtering"]
    G["Missing Value Handling"]
    H["Numerical Range Validation"]
    I["Cleaned Dataset: 13,317 Observations"]
    J["Categorical Feature Normalization"]
    K["Property Characteristics Validation"]
    L["Feature Selection"]
    M["Repeated Observation Removal"]
    N["Geographic Address Validation"]
    O["Final Dataset: 13,218 Observations"]
    P["Statistical Analysis"]
    Q["Machine Learning"]

    A --> B --> C --> D --> E --> F
    F --> G --> H --> I
    I --> J --> K --> L --> M --> N --> O
    O --> P
    O --> Q

    classDef source fill:#DBEAFE,stroke:#2563EB,color:#172554
    classDef process fill:#F1F5F9,stroke:#64748B,color:#0F172A
    classDef result fill:#DCFCE7,stroke:#16A34A,color:#14532D

    class A source
    class B,C,D,E,F,G,H,J,K,L,M,N process
    class I,O,P,Q result
```

## Preprocessing Objectives

- Remove duplicate and potentially repeated observations.
- Retain monthly rental listings priced in AMD.
- Restrict the geographic scope to Yerevan.
- Handle missing and inconsistent values.
- Normalize categorical property characteristics.
- Validate numerical property characteristics.
- Prepare relevant features for machine learning.
- Prevent target leakage during model training.

## Generated Datasets

- cleaned_rentals.csv
- model_ready_rentals.csv
- final_rentals.csv

## Final Dataset

The final dataset contains 13,218 historical monthly
rental observations and 13 predictive features.

## Limitations

Geographic validation relies on textual address information
rather than verified geographic coordinates.

Restricting the dataset to AMD listings may introduce
selection bias.

Repeated observation removal does not guarantee that
every remaining listing represents a unique apartment.