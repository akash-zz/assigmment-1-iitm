import os

import pandas as pd
from sklearn.preprocessing import StandardScaler


def transform_data():
    train_val = pd.read_csv("data/prepared/train_val.csv")
    test = pd.read_csv("data/prepared/test.csv")

    X_train = train_val.drop("price", axis=1)
    y_train = train_val["price"]
    X_test = test.drop("price", axis=1)
    y_test = test["price"]

    scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns
    )
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    train_transformed = pd.concat(
        [X_train_scaled, y_train.reset_index(drop=True)], axis=1
    )
    test_transformed = pd.concat([X_test_scaled, y_test.reset_index(drop=True)], axis=1)

    os.makedirs("data/transformed", exist_ok=True)
    train_transformed.to_csv("data/transformed/train.csv", index=False)
    test_transformed.to_csv("data/transformed/test.csv", index=False)


if __name__ == "__main__":
    transform_data()
