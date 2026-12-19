# RentWise Yerevan 2.0 - architecture

```mermaid
flowchart LR
    subgraph SRC[Sources]
        W[Web listing pages<br/>robots.txt + rate limit]
        F[Saved HTML pages]
        C[CSV export / Kaggle]
    end
    subgraph KE[Knowledge engineering]
        O[(Yerevan ontology<br/>OWL + RDF)]
        R[SPARQL rules:<br/>MetroAccessible, CentralLocation,<br/>UniversityHub -> value tier]
        O --- R
    end
    subgraph DATA[Data layer]
        P[Parser + validation + geocoding]
        DB[(SQLite: listings,<br/>price_history, review_queue,<br/>index_snapshots, job_runs)]
    end
    subgraph AN[Analytics - Pandas + scikit-learn]
        M[Geo-aware model<br/>log-price, HistGradientBoosting]
        U[Local sigma +<br/>conformal interval]
        I[Neighbourhood price index<br/>median ppm2 + quality-adjusted]
        X[Fraud engine<br/>noisy-OR + IsolationForest]
    end
    subgraph ORCH[Orchestration]
        CR[cron / GitHub Actions /<br/>APScheduler]
        J[weekly job:<br/>harvest -> expire -> purge -> score -> index -> queue]
    end
    subgraph IF[Interfaces]
        A[REST API - FastAPI<br/>/v1/valuation /v1/assess]
        S[Streamlit dashboard]
        H[Human review]
    end
    W --> P
    F --> P
    C --> P
    P --> DB
    O --> P
    O --> M
    DB --> M --> U
    U --> X
    M --> I
    X --> DB
    I --> DB
    CR --> J --> DB
    DB --> A
    DB --> S
    X --> H
    H -->|decisions excluded from retraining| M
    O --> A
```
