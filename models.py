"""Compare the original classifiers using a shared held-out employee sample."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from workforce import NUMERIC_COLUMNS, TEXT_COLUMNS

SEED = 42
MODEL_NUMERIC = [c for c in NUMERIC_COLUMNS if c not in (
    "employee_number", "employee_count", "standard_hours", "age"
)]
MODEL_TEXT = [c for c in TEXT_COLUMNS if c not in (
    "attrition", "over18", "gender", "marital_status"
)]


def evaluate_models(employees):
    X = employees[MODEL_NUMERIC + MODEL_TEXT].astype(
        {**dict.fromkeys(MODEL_NUMERIC, float), **dict.fromkeys(MODEL_TEXT, object)}
    ).fillna(float("nan"))
    y = employees["attrition"].eq("Yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
    }
    scores, matrices = {}, {}
    for name, classifier in classifiers.items():
        preprocessor = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
             MODEL_NUMERIC),
            ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                          OneHotEncoder(handle_unknown="ignore")), MODEL_TEXT),
        ], verbose_feature_names_out=False)
        pipeline = make_pipeline(preprocessor, classifier)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        scores[name] = {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1-score": f1_score(y_test, predictions, zero_division=0),
        }
        matrices[name] = confusion_matrix(y_test, predictions, labels=[0, 1])
        if name == "Random Forest":
            importance = pd.Series(
                classifier.feature_importances_, index=preprocessor.get_feature_names_out()
            ).sort_values(ascending=False)

    return pd.DataFrame.from_dict(scores, orient="index"), matrices, importance
