import numpy as np
import pandas as pd

from neural_network import train_network

def array_scaler(raw_array: np.ndarray) -> np.ndarray:
    # Takes an array of raw values and outputs a scaled array
    # Values in the array are scaled along rows and scales the values between 0 and 1
    #
    # Input:
    #   raw_array: Array of raw values
    #
    # Output:
    #   scaled_array: Array of scaled values between 0 and 1
    #
    # Author: Jabir

    min_value_array: np.ndarray = np.min(raw_array, axis=1, keepdims=True)
    max_value_array: np.ndarray = np.max(raw_array, axis=1, keepdims=True)

    scaled_array: np.ndarray = (raw_array - min_value_array) / (max_value_array - min_value_array)
    return scaled_array


# Data Handling and Setup

# Constants
TOTAL_ITERATIONS: int = 10000
LEARNING_RATE: float = 0.05

# Read the data frame from the CSV file and split the coloumns into the input and output arrays
batteryDataFrame: pd.DataFrame = pd.read_csv("battery_data_frame.csv")
inputArray: np.ndarray = batteryDataFrame[["Voltage", "Current", "Temperature"]].to_numpy()
outputArray: np.ndarray = batteryDataFrame[["SOC"]].to_numpy()

# Data fram formats the arrays as 1000 rows and 3/1 cols thus, transpose to give the format:
# features as rows and examples as cols
# Afterwards, scale the arrays
inputArray = array_scaler(np.transpose(inputArray))
outputArray = array_scaler(np.transpose(outputArray))

# Split the arrays into training and testing sets
# First 800 are training and the rest are testing sets
trainingSetInput: np.ndarray = inputArray[:, 0:800]
testingSetInput: np.ndarray = inputArray[:, 800:]
trainingSetOutput: np.ndarray = outputArray[:, 0:800]
testingSetOutput: np.ndarray = outputArray[:, 800:]


# Call the training function

trainedParameters: tuple[np.ndarray, ...] = train_network(trainingSetInput, trainingSetOutput, TOTAL_ITERATIONS, LEARNING_RATE)

weightOne, weightTwo, weightThree, weightFour, weightFive, biasOne, biasTwo, biasThree, biasFour, biasFive = trainedParameters
