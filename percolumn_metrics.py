import math as m
import pandas as pd
import numpy as np

def Accuracy(zhibiao, raw_data, raw_predictions, n):

    Data = raw_data
    test_iterations = min(len(raw_predictions), len(Data) - n - 1)

    Ei_2_sum = 0

    for j in range(test_iterations):

        if j % 20 == 0:
            print(f"[{zhibiao}] Testing step {j}/{test_iterations}")

        target_index = j + n 
        prev_value = Data[target_index]
        Y_prediction = raw_predictions[j]

        Ei = 0 if prev_value == 0 else abs(prev_value - Y_prediction) / prev_value
        Ei_2_sum += Ei * Ei

    accuracy = 1 - np.sqrt(Ei_2_sum / test_iterations)
    print(f"Accuracy for {zhibiao}: {accuracy:.4f}")
    return accuracy


def load_predictions_from_txt(filepath):
    return np.loadtxt(filepath)


if __name__ == '__main__':

    n = 7  # must match model

    # Load dataset
    test_df = pd.read_csv("datasets/test_weather.csv")

    # 👉 CHANGE THIS to your actual column name
    column_name = "Wind Speed"   # or "Max Temperature" depending on your CSV

    # Load predictions
    predictions = load_predictions_from_txt(f"./predictions_{column_name}/test_predictions.txt")

    # Extract actual values
    raw_values = test_df[column_name].values

    # Compute accuracy
    acc = Accuracy(
        zhibiao=column_name,
        raw_data=raw_values,
        raw_predictions=predictions,
        n=n
    )

    print(f"{column_name} accuracy: {acc:.4f}")