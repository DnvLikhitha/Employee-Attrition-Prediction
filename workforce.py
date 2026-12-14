"""Shared data loading, quality checks and workforce summaries."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
TEXT_COLUMNS = [
    "attrition", "business_travel", "department", "education_field", "gender",
    "job_role", "marital_status", "over18", "over_time",
]
NUMERIC_COLUMNS = [
    "age", "daily_rate", "distance_from_home", "education", "employee_count",
    "employee_number", "environment_satisfaction", "hourly_rate", "job_involvement",
    "job_level", "job_satisfaction", "monthly_income", "monthly_rate",
    "num_companies_worked", "percent_salary_hike", "performance_rating",
    "relationship_satisfaction", "standard_hours", "stock_option_level",
    "total_working_years", "training_times_last_year", "work_life_balance",
    "years_at_company", "years_in_current_role", "years_since_last_promotion",
    "years_with_curr_manager",
]
SOURCE_COLUMNS = NUMERIC_COLUMNS + TEXT_COLUMNS
GROUPS = {
    "age_group": ("age", [-np.inf, 25, 35, 45, 55, np.inf],
                  ["Under 25", "25–34", "35–44", "45–54", "55+"]),
    "salary_group": ("monthly_income", [-np.inf, 3000, 6000, 10000, np.inf],
                     ["Under 3,000", "3,000–5,999", "6,000–9,999", "10,000+"]),
    "tenure_group": ("years_at_company", [-np.inf, 2, 6, 11, np.inf],
                     ["0–1 years", "2–5 years", "6–10 years", "11+ years"]),
}
SEGMENTS = {
    "department": "Department", "job_role": "Job role", "over_time": "Overtime",
    "salary_group": "Salary group", "tenure_group": "Company tenure",
    "job_satisfaction": "Job satisfaction", "work_life_balance": "Work-life balance",
    "age_group": "Age group",
}


def read_source_csv():
    data = pd.read_csv(CSV_PATH)
    data.columns = [re.sub(r"(?<=[a-z])(?=[A-Z])", "_", col).lower() for col in data]
    return data


def clean_employees(data):
    """Normalize the IBM source columns and check fields used in reporting."""
    data = data[SOURCE_COLUMNS].copy()
    for column in TEXT_COLUMNS:
        data[column] = data[column].astype("string").str.strip().replace("", pd.NA)
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column]).astype("Int64")

    data = data.drop_duplicates().reset_index(drop=True)
    required = [
        "employee_number", "attrition", "department", "job_role", "over_time",
        "age", "monthly_income", "years_at_company", "job_satisfaction", "work_life_balance",
    ]
    if data[required].isna().any().any():
        raise ValueError("Required workforce fields contain missing values.")
    if data["employee_number"].duplicated().any():
        raise ValueError("Employee numbers must be unique after removing duplicate rows.")
    for column in ("attrition", "over_time"):
        if not data[column].isin(["Yes", "No"]).all():
            raise ValueError(f"{column} must contain Yes or No.")
    for column in ("job_satisfaction", "work_life_balance"):
        if not data[column].between(1, 4).all():
            raise ValueError(f"{column} must be between 1 and 4.")
    if data[["age", "monthly_income", "years_at_company"]].lt(0).any().any():
        raise ValueError("Age, monthly income and company tenure must be nonnegative.")
    return data


def add_groups(data):
    data = data.copy()
    for name, (column, bins, labels) in GROUPS.items():
        data[name] = pd.cut(data[column], bins, labels=labels, right=False)
    data["left_company"] = data["attrition"].eq("Yes").astype(int)
    return data


def summarize(data, group):
    summary = data.groupby(group, observed=True, sort=True)["left_company"].agg(
        employees="size", attritions="sum"
    )
    return summary.assign(proportion=summary["attritions"] / summary["employees"]).reset_index()


def iqr_review(data, fields):
    values = data[fields]
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    return pd.DataFrame({
        "lower_fence": lower,
        "upper_fence": upper,
        "flagged": (values.lt(lower) | values.gt(upper)).sum(),
    })
