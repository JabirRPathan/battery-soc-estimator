import numpy as np
import pandas as pd

# Read the data frame from the CSV file and split the coloumns into the input and output arrays
batteryDataFrame: pd.DataFrame = pd.read_csv("battery_data_frame.csv")
inputArray: np.ndarray = batteryDataFrame[["Voltage", "Current", "Temperature"]].to_numpy()
outputArray: np.ndarray = batteryDataFrame[["SOC"]].to_numpy()