# RentWise Yerevan — v2

**Algorithmic Rental Housing Market Fair-Price Estimator** · UFAR S5, 2026–2027

We built a Python application to study rental asking prices in Yerevan and compare an advertised rent with a model estimate. The new version adds an ontology, geographic value tiers, uncertainty estimates, an index, suspicious-ad flags, a review queue, automated inventory processing and a FastAPI REST service.

## Run the demo (no dataset download required)

Use Python 3.12 and run these commands from the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/main.py
```

The bundled demo model and database contain **only synthetic data**. On a fresh clone the four new pages can run without the Kaggle CSV. They do not represent current rental prices. To regenerate the demo, run `python -m rentwise.jobs bootstrap-demo --weeks 8 --retrain`.

For the coordinate REST API, open a second terminal, activate the same environment and run:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs to use Swagger; see `docs/DEFENSE_GUIDE.md`. The Streamlit UI and REST API are separate services. The previously deployed v1 URL is not evidence that v2 has been deployed.

To resolve demo review items, set your own secret in the terminal before starting either service: `export RENTWISE_API_KEY='your-private-key'`. Enter the same key in the review page or the API's X-API-Key header. With no key configured, reviews are read-only. Real listing details are protected by that key. Do not commit it.

## Reproduce the historical experiments

Download the original apartment-rent CSV from https://www.kaggle.com/datasets/molchoun/real-estate-data-armenia and respect its license (see `data/DATA_LICENSE.md`). Place `apartments_for_rent.csv` under `data/`. Then run:

```bash
python preprocessing/clean_data.py
python preprocessing/prepare_features.py
python preprocessing/finalize_data.py
python models/final_model.py
python -m rentwise.train --csv data/final_rentals.csv
python -m rentwise.jobs weekly --source csv
python -m pytest -q
```

The real CSVs, historic database and real trained artifacts remain local and git-ignored. The CSV import creates a separate historical snapshot dated 2023-01-07, not current inventory. Real model and real inventory are preferred locally when both exist. Restart Streamlit and the API when changing artifacts. To explicitly use the demo or the historical files, configure both `RENTWISE_DB` and `RENTWISE_MODEL` together before starting either service.

### Real-data results (reproduced in this revision)

13,218 observations (November 2022–January 2023); 10,567 training and 2,651 held-out observations.

| Candidate | Grouped CV MAE (AMD) | Holdout MAE (AMD) | Holdout R² |
|---|---:|---:|---:|
| Address-string Ridge benchmark | 76,618 | 76,961 | 0.4390 |
| Geo-feature Ridge | 81,121 | 82,102 | 0.3744 |
| Geo-feature histogram gradient boosting (selected for coordinate API) | 78,647 | 80,016 | 0.4007 |

The address-string benchmark is not eligible for the coordinate-only endpoint because an exact address is not an input. Only 14.24% of the historical listings matched a district; no GPS coordinates are provided. The selected geo-compatible model works at district resolution, not street or building resolution. Its holdout RMSE was 112,407 AMD, and the nominal 90% residual-calibrated prediction interval covered 89.21% of the holdout. These are historical evaluation results, not current-market accuracy. See `docs/geo_model_metrics.json` for full metrics and `docs/geo_model_metrics.DEMO.json` for separate synthetic results.

## Requirements and limitations

- Listing parser works on supplied fixture HTML and saved pages. Selectors need adjustment and verification against an authorized real source; no live List.am harvest was verified.
- The ontology uses approximate landmarks and nearest-district/centroid heuristics, not official boundaries. OSM refresh is optional and was not run in this revision.
- The price index updates after each successful pipeline run. The included demo has eight simulated weekly snapshots. The historical dataset yields one retrospective snapshot.
- Fraud scores are heuristic risk indicators, not calibrated fraud probabilities, proof of crime, or legal findings of predatory pricing. A reviewer decides. No labeled real fraud data were available.
- The weekly GitHub Actions workflow runs an **offline simulation**. Actual live scheduling is configured separately on a private server using `deploy/crontab` / `rentwise.scheduler` only once an authorized source, tested selectors and a real model are available. It has not been activated here.
- 89 v2 tests plus 28 original tests passed with local historical artifacts (117 total); a fresh clone without the original data skips the 28 legacy tests.
- The 90% interval uses out-of-fold residual calibration, not a formal split-conformal guarantee; the AMD scale is a first-order approximation of log-rent residual scale.

The implementation and remaining gaps are listed in `docs/REQUIREMENTS_TRACEABILITY.md`. The original project description is preserved below.

---

# Original project description (v1)

## 1. About Our Project

RentWise Yerevan is a web application that estimates apartment rental prices in Yerevan using machine learning.

We chose this topic because finding an apartment at a reasonable price in Yerevan can be difficult. Apartments with similar characteristics can have very different rental prices, and it is not always easy to understand why.

Our idea was to use real rental data to study these differences and build an application that estimates how much an apartment could cost based on its characteristics.

**Online application:** https://rentwise-yerevan.streamlit.app

## 2. What Can Our Application Do?

The original (v1) application has three main pages; v2 adds four more (see the top of this file).

### Price Estimator

The user enters information about an apartment, such as its:

- Location
- Floor area
- Number of rooms
- Number of bathrooms
- Floor
- Construction type
- Renovation
- Furniture
- Balcony
- Elevator

Based on this information, our machine learning model estimates the monthly rental price.

The user can also enter the advertised price and compare it with the estimated price.

### Market Analytics

On this page, users can explore information about the rental market in Yerevan.

We created different charts to show:

- The distribution of rental prices
- The relationship between apartment size and rental price
- Rental prices based on the number of rooms
- Rental prices based on renovation
- Rental prices in different locations

### Methodology

This page explains which dataset we used, how our model works, how well it performs and what its limitations are.

## 3. Our Dataset

We used the Real Estate Data Armenia dataset from Kaggle. The original information was collected from List.am.

Dataset link:  
https://www.kaggle.com/datasets/molchoun/real-estate-data-armenia

The dataset contained more than 40,000 rental listings before cleaning.

We did not use all the original records because some of them were duplicates, contained incorrect information, represented daily rentals or were outside the scope of our project.

After cleaning and preparing the data, we had:

| Information | Value |
|---|---|
| Number of rental observations | 13,218 |
| City | Yerevan |
| Currency | AMD |
| Rental type | Monthly |
| Data period | November 2022 – January 2023 |
| Number of prediction features | 13 |

The dataset is available under the CDLA-Sharing-1.0 license.

More information about the dataset license can be found in [data/DATA_LICENSE.md](data/DATA_LICENSE.md).

We did not upload the original dataset to GitHub. Anyone who wants to reproduce our full project can download it from Kaggle.

## 4. What We Did

### Step 1 – Understanding the Data

Before building the model, we explored the original dataset to understand what information was available.

We checked the columns, missing values, rental prices, currencies, locations and duplicate records.

This helped us understand which information could be useful for predicting rental prices.

### Step 2 – Cleaning the Data

The original dataset was not ready to use directly.

We cleaned it by:

- Removing duplicate records.
- Keeping monthly rentals.
- Keeping prices in AMD.
- Removing records with missing important information.
- Removing unrealistic or invalid values using selected limits.
- Checking apartment characteristics.
- Checking whether addresses mentioned Yerevan.
- Organizing categorical information such as furniture and renovation.

We also calculated the rental price per square meter for our analysis.

### Step 3 – Analyzing the Rental Market

After cleaning the dataset, we calculated different statistics and created charts to understand the rental market better.

Some of our results were:

| Statistic | Result |
|---|---:|
| Number of observations | 13,218 |
| Average monthly rent | 364,542 AMD |
| Median monthly rent | 350,000 AMD |
| Average apartment size | 66.2 m² |

We also studied how apartment size, renovation, location and other characteristics were related to rental prices.

### Step 4 – Training Machine Learning Models

Instead of choosing only one algorithm, we tested several models to see which one worked better with our dataset.

We tested:

- Linear Regression
- Ridge Regression
- Random Forest
- Gradient Boosting
- Extra Trees

We also used a simple median prediction as a starting point.

We separated the data into training and testing sets. We grouped similar listings to reduce the possibility of having very similar apartments in both sets.

We used five-fold grouped cross-validation to compare the models during training.

### Step 5 – Choosing the Final Model

After comparing the results, we selected Ridge Regression with alpha = 10.

It gave slightly better results than Linear Regression and the other tested models during cross-validation.

| Model | MAE (AMD) | RMSE (AMD) | R² |
|---|---:|---:|---:|
| Ridge Regression | 79,230 | 125,678 | 0.4150 |
| Linear Regression | 79,324 | 125,848 | 0.4133 |
| Random Forest | 79,678 | 129,217 | 0.3821 |
| Gradient Boosting | 79,687 | 130,219 | 0.3688 |
| Extra Trees | 80,259 | 131,218 | 0.3635 |

### Step 6 – Building the Application

After training our model, we used Streamlit to create a web application.

Our goal was to make the model usable by people who do not have programming or machine learning knowledge.

We created input fields, buttons, charts, navigation between pages and error messages for incorrect inputs.

### Step 7 – Testing the Application

We wrote automated tests to check our data, model and application.

We also tested the application manually to make sure that the pages, buttons, predictions and charts worked correctly.

### Step 8 – Putting the Application Online

Finally, we deployed our application using Streamlit Community Cloud.

This allows authorized users to open the application directly in their browser without installing Python or downloading the project.

## 5. Final Model Results

Our original model was trained using 10,567 observations and evaluated using 2,651 observations.

| Metric | Result |
|---|---:|
| MAE | 78,636 AMD |
| RMSE | 107,801 AMD |
| R² | 0.4488 |
| Median absolute error | 60,415 AMD |

The MAE means that our predictions differed from the advertised rental prices by approximately 78,636 AMD on average.

The R² score shows that our model explains around 44.88% of the variation in rental prices in the evaluation set.

These results show that apartment characteristics are useful for estimating rental prices, but there are still other factors that our model cannot explain.

## 6. Which Apartment Characteristics Matter Most?

We wanted to understand which apartment characteristics were most useful for our model.

We used permutation importance and found that the leading features in our original model were:

1. Floor area
2. Renovation
3. Location
4. Construction type
5. Balcony

This does not mean that these characteristics directly cause higher or lower prices. It means that they helped our model make predictions.

## 7. Our Two Application Versions

During deployment, we decided not to upload individual rental records or detailed apartment addresses.

For this reason, our GitHub repository contains two branches.

### Main Branch

The `main` branch contains our complete original project, including:

- Data preprocessing
- Statistical analysis
- Original machine learning model training
- Interactive market analytics
- Tests
- Technical documentation

This version uses more detailed location information.

### Deployment Branch

The `deployment` branch contains the version that is available online.

For this version, we replaced detailed locations with district-level information and trained a separate model.

We also replaced individual rental observations in the dashboard with grouped statistics.

The online application does not need the original rental dataset to work.

### Comparison of the Two Models

| Metric | Original Model | Online Model |
|---|---:|---:|
| MAE | 78,636 AMD | 83,912 AMD |
| RMSE | 107,801 AMD | 113,947 AMD |
| R² | 0.4488 | 0.3841 |

The online model is slightly less accurate because it has less detailed location information.

However, we decided that reducing the amount of detailed information used online was more important for our deployment.

These changes reduce privacy risks, but we do not claim that they provide complete anonymization.

## 8. Technologies We Used

| Technology | Why We Used It |
|---|---|
| Python | Main programming language |
| Pandas | Cleaning and analyzing data |
| NumPy | Numerical calculations |
| Scikit-learn | Training and evaluating models |
| Streamlit | Building the web application |
| Plotly | Interactive charts |
| Matplotlib | Data visualization |
| Seaborn | Statistical charts |
| Joblib | Saving and loading trained models |
| Pytest | Automated testing |
| Git and GitHub | Managing and sharing our code |
| Streamlit Community Cloud | Hosting our application |

## 9. Project Structure

The main folders in our repository are:

| Folder | Description |
|---|---|
| `preprocessing/` | Scripts for cleaning and preparing data |
| `analysis/` | Statistical analysis |
| `models/` | Machine learning training and evaluation |
| `visualizations/` | Scripts for creating charts |
| `app/` | Streamlit application |
| `tests/` | Automated tests |
| `data/` | Local datasets and dataset documentation |
| `docs/` | Results, figures and technical documentation |
| `.streamlit/` | Application configuration |

The `requirements.txt` file contains the Python libraries needed to run the project.

## 10. How to Run Our Project

There are three ways to use our application.

### Option 1 – Use the Online Application

Open:

https://rentwise-yerevan.streamlit.app

Depending on the sharing settings, you may need permission to access the application.

### Option 2 – Run the Deployment Version Locally

Clone the repository:

```bash
git clone https://github.com/yeganyanmilena/RentWise-Yerevan.git
cd RentWise-Yerevan
git switch deployment
```

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Start the application:

```bash
python -m streamlit run app/main.py
```

Open http://localhost:8501 in your browser.

The deployment version already contains the trained model and grouped statistics, so downloading the original dataset is not necessary.

### Option 3 – Reproduce the Complete Project

To reproduce our original research, use the `main` branch:

```bash
git switch main
```

Python 3.12 is recommended.

Create and activate a virtual environment, then install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Download `apartments_for_rent.csv` from Kaggle and place it inside the `data/` folder.

Run the preprocessing scripts:

```bash
python preprocessing/clean_data.py
python preprocessing/prepare_features.py
python preprocessing/finalize_data.py
```

Generate the statistical results and charts:

```bash
python analysis/statistical_analysis.py
python visualizations/generate_charts.py
```

Train and evaluate the models:

```bash
python models/train_models.py
python models/optimize_models.py
python models/final_model.py
python models/feature_importance.py
```

Finally, launch the application:

```bash
python -m streamlit run app/main.py
```

## 11. Testing

Testing was an important part of our project because we wanted to make sure that our application worked correctly.

We created 28 automated tests.

| Test Type | Number of Tests | Result |
|---|---:|---|
| Data validation | 11 | Passed |
| Machine learning | 10 | Passed |
| Application functionality | 7 | Passed |
| Total | 28 | Passed |

To run the tests, first generate the required dataset and model files, then execute:

```bash
python -m pytest tests/ -v
```

We also tested the installation in a separate environment to check that the original project could be reproduced.

## 12. Accessibility

We wanted our application to be simple and comfortable to use.

We checked accessibility using Google Chrome Lighthouse and manual keyboard navigation.

During this process, we improved:

- Text contrast
- Heading order
- Input labels
- Keyboard navigation
- Error messages
- Organization of the pages

Our original Price Estimator page received an accessibility score of 81 at first. After making improvements, the score increased to 88 out of 100.

Some accessibility issues remain in interface elements generated by Streamlit.

We do not claim that our application is fully ADA or WCAG compliant.

## 13. Difficulties and Limitations

During the project, we faced several difficulties.

The original dataset contained missing values, duplicates and inconsistent location information. Cleaning and preparing the data was therefore an important part of our work.

Another difficulty was that our dataset was collected between November 2022 and January 2023. Because of this, our predictions cannot be considered current rental prices.

Other limitations include:

- Advertised prices may be different from the prices tenants actually pay.
- We only used monthly rental listings priced in AMD.
- Some locations have very few observations.
- Most records do not have a clearly identified district.
- Our geographical checks are based on written addresses.
- Some apartment characteristics are missing or inconsistent.
- Our final testing set was previously inspected during model development.
- The model cannot consider every factor that affects rental prices.

Our application gives an estimated historical rental price, not an exact or guaranteed fair price.

## 14. What We Learned

Through this project, we gained practical experience in working with a real dataset and building a complete application.

We learned how to clean and prepare data, compare machine learning algorithms, evaluate their performance and connect a trained model to a web application.

We also learned that building a machine learning project is not only about training a model. Data quality, testing, documentation, accessibility and deployment are also important.

Working on this project helped us understand how different parts of a software project are connected.

## 15. Future Improvements

If we continue working on RentWise Yerevan, we would like to:

- Collect more recent rental data.
- Include rental prices in different currencies.
- Improve location identification.
- Add interactive maps.
- Include more apartment characteristics.
- Improve prediction accuracy.
- Evaluate the model using new independent data.
- Improve accessibility.
- Maintain and update the online application.

## 16. Our Team

This project was developed as part of Project S5 at the French University of Armenia.

- Milena Yeganyan
- Elen Yeghiazaryan
- Lia Sargsyan
- Melanya Martirosyan

Faculty of Informatics and Mathematics  
Academic Year 2026–2027

## 17. Final Note

RentWise Yerevan was developed for educational purposes. Our goal was to understand the rental housing market using data and create a practical application based on what we learned.

The application should not be used as a professional property valuation tool.

## Latest updates — December 19, 2026

- Live retrieval of published rental statistics from YerevanEstate.
- Weekly scheduled retrieval of public market statistics.
- OpenStreetMap data for 10 metro stations and 41 universities.
- Retrained geographical models.
- 117 automated tests passed.

Individual live listing collection remains unverified.
