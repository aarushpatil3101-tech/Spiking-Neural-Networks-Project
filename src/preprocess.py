import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

def load_and_preprocess(file_path):
    df = pd.read_csv(file_path)
    X = df.drop("failure", axis=1)
    y = df["failure"]
    scaler = MinMaxScaler()
    X = scaler.fit_transform(X)
    return train_test_split(X, y, test_size=0.2, random_state=42)
