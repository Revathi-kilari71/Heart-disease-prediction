import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from xgboost import XGBClassifier

df = pd.read_csv("Cardiovascular_Disease_Dataset.csv")

df.drop(columns=["patientid", "slope"], inplace=True, errors="ignore")

df = df[(df["restingBP"] >= 80) & (df["restingBP"] <= 220)]
df = df[(df["maxheartrate"] >= 60) & (df["maxheartrate"] <= 220)]
df = df[df["oldpeak"] >= 0]

df["hypertension"] = (df["restingBP"] >= 140).astype(int)
df["high_cholesterol"] = (df["serumcholestrol"] >= 240).astype(int)
df["tachycardia"] = (df["maxheartrate"] >= 150).astype(int)
df["high_oldpeak"] = (df["oldpeak"] >= 2).astype(int)

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

xgb_base = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42
)

xgb_params = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 2, 3, 5],
    "gamma": [0, 0.1, 0.2],
    "reg_alpha": [0, 0.01, 0.1],
    "reg_lambda": [1, 2, 3]
}

xgb_search = RandomizedSearchCV(
    estimator=xgb_base,
    param_distributions=xgb_params,
    n_iter=40,
    scoring="accuracy",
    cv=5,
    verbose=1,
    random_state=42,
    n_jobs=-1
)

xgb_search.fit(X_train, y_train)

xgb_model = xgb_search.best_estimator_

joblib.dump(xgb_model, "xgboost_model.pkl")

print("Model trained and saved successfully.")
print("Best Parameters:", xgb_search.best_params_)