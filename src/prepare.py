import os

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def prepare_data():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)

    random_state = params["prepare"]["random_state"]

    print("Loading raw data...")
    df = pd.read_csv("data/raw/kc_house_data.csv")

    print("Splitting data...")
    train_val, test = train_test_split(df, test_size=0.10, random_state=random_state)

    os.makedirs("data/prepared", exist_ok=True)
    train_val.to_csv("data/prepared/train_val.csv", index=False)
    test.to_csv("data/prepared/test.csv", index=False)
    print("Data preparation complete! Files saved to data/prepared/")


if __name__ == "__main__":
    prepare_data()
