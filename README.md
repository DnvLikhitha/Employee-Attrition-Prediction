# Workforce Attrition Analytics

A data analytics portfolio project that explores where recorded departures are concentrated across a fictional workforce. The Python notebook and Streamlit dashboard both use the bundled IBM HR CSV.

## Project features

- **Workforce dashboard** with six KPIs, interactive Plotly charts, and filters for department, job role, overtime, salary and age. The CSV download contains the selected rows without employee IDs.
- **Data quality and EDA** covering types, missing values, duplicates, outliers and comparisons across employee groups.
- **Model evaluation** comparing Logistic Regression and Random Forest, with confusion matrices and Random Forest feature importance. Both use a common stratified holdout and preprocessing fitted on training rows.

**Stack** · Python, Pandas, NumPy, Streamlit, Plotly, Matplotlib, Seaborn and Scikit-learn.

## How the project works

1. **Start with the CSV.** Each row represents one employee. `Attrition` records whether that employee left. `workforce.py` standardizes column names and types, validates the data, and defines age, salary and company-tenure bands. It counts leavers by turning each Yes into 1 and each No into 0.
2. **Explore the data.** The notebook calls the shared data functions, checks for missing values, duplicates and outliers, and compares attrition across employee groups. Outlier checks flag unusual values for review.
3. **View the dashboard.** `app.py` reads the CSV. The sidebar filters select rows, and the KPI cards, charts, insights and download all use that selection. Attrition proportion is the number of recorded leavers divided by the number of employees in the selection.
4. **Compare the two models.** `models.py` trains the original Logistic Regression and Random Forest on 80% of the bundled CSV and evaluates both on the same remaining 20%. Preprocessing learns from training rows only. The notebook and dashboard display the same evaluation, which is independent of the sidebar filters.

## Dashboard preview

![Workforce overview with filters, six KPIs and two attrition charts](docs/dashboard.png)

[View the model evaluation screenshot](docs/model-evaluation.png).

## Run locally

From the project folder, create an environment, install the dependencies and start Streamlit. These commands use PowerShell and work without activating the environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, substitute `.venv/bin/python` for `.\.venv\Scripts\python.exe`. Open the local URL printed by Streamlit. The dashboard reads the bundled CSV automatically.

Open [Workforce_Attrition_Analytics.ipynb](Workforce_Attrition_Analytics.ipynb) in VS Code with the Jupyter extension, select the project environment as its kernel and run all cells. For browser-based notebook editing, install `jupyterlab` in the project environment and run `python -m jupyterlab` from that environment.

The original notebook contained an ngrok credential. Revoke it in ngrok and rotate it anywhere it was reused. Removing it from the notebook does not invalidate copies in old commits or downloads.

## Findings from the bundled dataset

The snapshot contains **1,470 employees**, **237 recorded leavers** and **1,233 retained employees**. The attrition proportion is **16.12%**. Average monthly salary is **6,502.93** in dataset units and average company tenure is **7.01 years**.

| Comparison | Observed attrition proportion |
| --- | --- |
| Department | Sales had the highest proportion at **20.6%** (92/446). Research & Development had the most departures, **133**, at **13.8%** (133/961). |
| Job role | Sales Representatives had the highest proportion at **39.8%** (33/83). Laboratory Technicians had the most departures, **62** (62/259). |
| Overtime | **30.5%** with overtime (127/416) versus **10.4%** without (110/1,054). |
| Monthly salary | **28.6%** below 3,000 (113/395) versus **8.9%** at 10,000 or higher (25/281). |
| Company tenure | **34.9%** at 0–1 years (75/215) versus **8.1%** at 11 years or more (20/246). |
| Job satisfaction | **22.8%** at score 1 (66/289) versus **11.3%** at score 4 (52/459). |
| Work-life balance | **31.25%** at score 1 (25/80) versus **14.2%** at score 3 (127/893). |

The source has 35 fields (26 integer and 9 text), no missing cells, no duplicate rows and no repeated employee IDs. The interquartile-range rule flags 114 monthly salary values and 104 company-tenure values. These plausible observations are retained.

### Model results

Results are for 294 held-out employees, including 47 recorded leavers, with a stratified 80/20 split, seed 42 and Scikit-learn 1.9.0. Precision, recall and F1 use attrition as the positive class. An always-retained prediction would achieve **84.01% accuracy** on the same split.

| Model | Accuracy | Precision | Recall | F1-score | TN / FP / FN / TP |
| --- | ---: | ---: | ---: | ---: | --- |
| Logistic Regression | 86.73% | 68.18% | 31.91% | 43.48% | 240 / 7 / 32 / 15 |
| Random Forest | 85.03% | 66.67% | 12.77% | 21.43% | 244 / 3 / 41 / 6 |

Logistic Regression found more of the recorded leavers, while both models missed more than half. The dashboard shows both confusion matrices and the forest's impurity-based feature importance.

## Dataset and limitations

- This is a fictional IBM HR dataset with no departure dates or defined observation window. The attrition proportion is a sample statistic and cannot be interpreted as annual turnover. [IBM HR Analytics Employee Attrition & Performance dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset).
- Comparisons are descriptive and influenced by subgroup size and workforce composition. The data cannot establish that overtime, salary, tenure or survey ratings caused departures.
- Salary is the dataset's `MonthlyIncome` field. The fixed salary bands use the dataset's units. Company tenure uses `YearsAtCompany`. Satisfaction and work-life balance are ordinal scores from 1 to 4.
- Model metrics come from one split at the classifiers' default decision thresholds, with no external or temporal validation. The sample is class-imbalanced. Higher feature importance indicates heavier use by the forest and can favor variables with more possible splits. The project supports aggregate analysis only.

## Project files

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit dashboard |
| `workforce.py` | Data validation, reporting bands and aggregation |
| `models.py` | Model pipelines and evaluation |
| `Workforce_Attrition_Analytics.ipynb` | Reproducible analysis with Matplotlib and Seaborn |
| `data/WA_Fn-UseC_-HR-Employee-Attrition.csv` | Original IBM source data |
| `docs/dashboard.png` | Screenshot of the workforce overview |
| `docs/model-evaluation.png` | Screenshot of the model comparison |
| `requirements.txt` | Python packages installed for the project |
| `.gitignore` | Keeps local credentials, the virtual environment and caches out of version control |
| `.streamlit/config.toml` | Dashboard colors and font |
| `README.md` | Project walkthrough, setup, results and limitations |

`.venv/` is the local Python environment created during setup.

Original project by [suryatejabatchu08](https://github.com/suryatejabatchu08/Employee-Attrition-Prediction). The original notebook and dataset are the foundation for this portfolio version.
