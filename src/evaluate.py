import json

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate_model():
    test_df = pd.read_csv("data/transformed/test.csv")
    model = joblib.load("models/model.joblib")

    X_test = test_df.drop("price", axis=1)
    y_true = test_df["price"]

    y_pred = model.predict(X_test)

    rmse = mean_squared_error(y_true, y_pred, squared=False)
    mae = mean_absolute_error(y_true, y_pred)

    metrics = {"rmse": rmse, "mae": mae}

    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"Evaluation complete. RMSE: {rmse:.2f}, MAE: {mae:.2f}")


if __name__ == "__main__":
    evaluate_model()
