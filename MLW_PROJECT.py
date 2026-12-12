from datetime import datetime
from zoneinfo import ZoneInfo
import airportsdata
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    classification_report,
    roc_auc_score,
    RocCurveDisplay,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier



flight_data = pd.read_csv(r"C:\Users\Asish Ansuman Dash\Documents\PYTHON\flights.csv",
                dtype={'ORIGIN_AIRPORT': str, 'DESTINATION_AIRPORT': str})

print(flight_data.info())
print("="*40)
print(flight_data.isnull().sum())
print("="*40)

airline_delay = flight_data.groupby("AIRLINE")["ARRIVAL_DELAY"].mean().sort_values(ascending=False)
plt.figure(figsize=(10, 6))
airline_delay.plot(kind="bar")
plt.title("Average Arrival Delay by Airline")
plt.xlabel("Airline")
plt.ylabel("Average Arrival Delay (Minutes)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

monthly_delay = flight_data.groupby("MONTH")["ARRIVAL_DELAY"].mean()
plt.figure(figsize=(10, 6))
monthly_delay.plot(kind="line", marker="o")
plt.title("Average Arrival Delay by Month")
plt.xlabel("Month")
plt.ylabel("Average Arrival Delay (Minutes)")
plt.xticks(range(1, 13))
plt.grid(True)
plt.tight_layout()
plt.show()

drop_cols = [
    'CANCELLATION_REASON', 
    'AIR_SYSTEM_DELAY', 
    'SECURITY_DELAY', 
    'AIRLINE_DELAY', 
    'LATE_AIRCRAFT_DELAY', 
    'WEATHER_DELAY',
    'TAXI_IN',
    'TAXI_OUT',
    'YEAR',
    'TAIL_NUMBER',
    'DEPARTURE_TIME',
    'WHEELS_OFF',
    'ELAPSED_TIME',
    'WHEELS_ON',
    'AIR_TIME',
    'CANCELLED',
    'DIVERTED',
]
flight_data = flight_data.drop(columns=drop_cols)
print(flight_data.info())
print("="*40)
print(flight_data.isnull().sum())

flight_data = flight_data.dropna(subset=["SCHEDULED_TIME", "ARRIVAL_DELAY", "ARRIVAL_TIME"]).copy()
y = flight_data[["ARRIVAL_DELAY", "ARRIVAL_TIME"]].copy()

#######################################################################
airports = airportsdata.load('IATA')
tz_offset = {
    code: datetime(2015, 1, 15, 12, 0, tzinfo=ZoneInfo(info['tz'])).utcoffset().total_seconds() / 3600
    for code, info in airports.items() if info['tz']
}

orig_offset = flight_data['ORIGIN_AIRPORT'].map(tz_offset)
dest_offset = flight_data['DESTINATION_AIRPORT'].map(tz_offset)

valid_mask = orig_offset.notna() & dest_offset.notna()
flight_data = flight_data[valid_mask].copy()
y = y[valid_mask].copy()

dep_clean = flight_data['SCHEDULED_DEPARTURE'].replace(2400, 0)
flight_data['SCHEDULED_DEPARTURE'] = (
    ((dep_clean // 100) * 60 + (dep_clean % 100) - orig_offset[valid_mask] * 60) % 1440
).astype(int)

arr_clean = flight_data['SCHEDULED_ARRIVAL'].replace(2400, 0)
flight_data['SCHEDULED_ARRIVAL'] = (
    ((arr_clean // 100) * 60 + (arr_clean % 100) - dest_offset[valid_mask] * 60) % 1440
).astype(int)

flight_data['SCHEDULED_TIME'] = flight_data['SCHEDULED_TIME'].astype(int)

###################################################################################################
keep_cols = [
    "ORIGIN_AIRPORT",
    "DESTINATION_AIRPORT",
    "SCHEDULED_DEPARTURE",
    "SCHEDULED_TIME",
    "DISTANCE",
    "SCHEDULED_ARRIVAL",
    "DEPARTURE_DELAY"
]
X = flight_data[keep_cols]

y = flight_data[["ARRIVAL_DELAY", "ARRIVAL_TIME"]].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


for col in ["SCHEDULED_TIME", "DISTANCE"]:
    Q1 = X_train[col].quantile(0.25)
    Q3 = X_train[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outlier_count = ((X_train[col] < lower) | (X_train[col] > upper)).sum()
    print(f"{col}: {outlier_count:,} outliers (Bounds: {lower:.1f} to {upper:.1f})")

# LINEAR REGRESSION MODEL

cat_cols = ["ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]
num_cols = [
    "SCHEDULED_DEPARTURE",
    "SCHEDULED_TIME",
    "DISTANCE",
    "SCHEDULED_ARRIVAL",
    "DEPARTURE_DELAY"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ]
)

lr_model = Pipeline(
    steps=[("preprocessor", preprocessor), ("regressor", LinearRegression())]
)

print("\n"+"Linear Regression Training...")
lr_model.fit(X_train, y_train)


y_pred = lr_model.predict(X_test)


print("\n" + "=" * 40)
print("LINEAR REGRESSION RESULTS")
print("=" * 40)
for i, target in enumerate(["ARRIVAL_DELAY", "ARRIVAL_TIME"]):
  mse = mean_squared_error(y_test.iloc[:, i], y_pred[:, i])
  rmse = np.sqrt(mse)
  mae = mean_absolute_error(y_test.iloc[:, i], y_pred[:, i])
  r2 = r2_score(y_test.iloc[:, i], y_pred[:, i])
  print(f"{target} -> RMSE: {rmse:.2f} mins | MAE: {mae:.2f} mins | R²: {r2:.4f}")

plt.figure(figsize=(7, 5))
plt.scatter(y_test["ARRIVAL_DELAY"][:1000], y_pred[:1000, 0], alpha=0.4)
plt.plot(
    [-50, 300], [-50, 300], color="red", linestyle="--", label="Ideal Line"
)

plt.title("Actual vs Predicted Arrival Delay (Linear Regression)")
plt.xlabel("Actual Delay (mins)")
plt.ylabel("Predicted Delay (mins)")
plt.legend()
plt.show()


# LIGHTGBM MODEL


lgbm_model = Pipeline([("prep", preprocessor),
    ("model",MultiOutputRegressor(LGBMRegressor(n_estimators=300, learning_rate=0.08, random_state=42, verbose=-1)))])

print("\n" + "LightGBM Training...")
lgbm_model.fit(X_train, y_train)
y_pred_lgbm = lgbm_model.predict(X_test)

print("\n" + "=" * 40)
print("LIGHTGBM RESULTS")
print("=" * 40)
for i, target in enumerate(["ARRIVAL_DELAY", "ARRIVAL_TIME"]):
  mse_lgbm = mean_squared_error(y_test.iloc[:, i], y_pred_lgbm[:, i])
  rmse_lgbm = np.sqrt(mse_lgbm)
  mae_lgbm = mean_absolute_error(y_test.iloc[:, i], y_pred_lgbm[:, i])
  r2_lgbm = r2_score(y_test.iloc[:, i], y_pred_lgbm[:, i])
  print(
      f"{target} -> RMSE: {rmse_lgbm:.2f} mins | MAE: {mae_lgbm:.2f} mins | R²:"
      f" {r2_lgbm:.4f}"
  )

plt.figure(figsize=(7, 5))
plt.scatter(y_test["ARRIVAL_DELAY"][:1000], y_pred_lgbm[:1000, 0], alpha=0.4)
plt.plot(
    [-50, 300], [-50, 300], color="red", linestyle="--", label="Ideal Line"
)

plt.title("Actual vs Predicted Arrival Delay (LightGBM Regressor)")
plt.xlabel("Actual Delay (mins)")
plt.ylabel("Predicted Delay (mins)")
plt.legend()
plt.show()


# XGBOOST CLASSIFIER MODEL 



y_train_clf = (y_train["ARRIVAL_DELAY"] > 15).astype("int8")
y_test_clf = (y_test["ARRIVAL_DELAY"] > 15).astype("int8")



for col in cat_cols:
    X_train[col] = X_train[col].astype("category")
    X_test[col] = X_test[col].astype("category")


neg_count = (y_train_clf == 0).sum()
pos_count = (y_train_clf == 1).sum()
scale_weight = neg_count / pos_count

xgb_clf = XGBClassifier(
    n_estimators=500,
    learning_rate=0.08,
    max_depth=6,
    tree_method="hist",
    enable_categorical=True,
    scale_pos_weight=scale_weight,
    device="cuda",
    eval_metric="auc",
    random_state=42
)

print("\nXGBoost Classifier Training...")
xgb_clf.fit(X_train, y_train_clf)


y_pred_xgb = xgb_clf.predict(X_test)
y_prob_xgb = xgb_clf.predict_proba(X_test)[:, 1]

print("\n" + "=" * 40)
print("XGBOOST CLASSIFIER RESULTS (Delay > 15 mins)")
print("=" * 40)
print("\nClassification Report:")
print(classification_report(y_test_clf, y_pred_xgb, target_names=["On-Time (0)", "Delayed (1)"]))


fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    y_test_clf,
    y_pred_xgb,
    display_labels=["On-Time", "Delayed"],
    cmap="Blues"
)
plt.title("Confusion Matrix (XGBoost Classifier)")
plt.tight_layout()
plt.show()

RocCurveDisplay.from_predictions(
    y_test_clf, y_prob_xgb, name="XGBoost Classifier"
)
plt.plot([0, 1], [0, 1], color="red", linestyle="--", label="Random Guess")
plt.title("ROC-AUC Curve (Delay > 15 mins)")
plt.legend()
plt.tight_layout()
plt.show()

