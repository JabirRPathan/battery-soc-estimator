import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from neural_network import train_network, test_network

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
TOTAL_ITERATIONS: int = 100000
LEARNING_RATE: float = 0.05

# Read the data frame from the CSV file and split the coloumns into the input and output arrays
batteryDataFrame: pd.DataFrame = pd.read_csv("battery_data_frame.csv")
inputArray: np.ndarray = batteryDataFrame[["Voltage", "Current", "Temperature"]].to_numpy()
outputArray: np.ndarray = batteryDataFrame[["SOC"]].to_numpy()
timeArray: np.ndarray = batteryDataFrame.index.to_numpy()

print("Data successfully downloaded")

# Data fram formats the arrays as 1000 rows and 3/1 cols thus, transpose to give the format:
# features as rows and examples as cols
# Afterwards, scale the arrays
inputArray = array_scaler(np.transpose(inputArray))
outputArray = array_scaler(np.transpose(outputArray))

# Randomise the data set
shuffledIndex: np.ndarray = np.random.permutation(inputArray.shape[1])
inputArray = inputArray[:, shuffledIndex]
outputArray = outputArray[:, shuffledIndex]
timeArray = timeArray[shuffledIndex]


# Split the arrays into training and testing sets
# First 800 are training and the rest are testing sets
trainingSetInput: np.ndarray = inputArray[:, 0:800]
testingSetInput: np.ndarray = inputArray[:, 800:]
trainingSetOutput: np.ndarray = outputArray[:, 0:800]
testingSetOutput: np.ndarray = outputArray[:, 800:]
testTime: np.ndarray = timeArray[800:]

print("Data successfully processsed")

# Call the training function

trainedParameters: tuple[np.ndarray, ...] = train_network(trainingSetInput, trainingSetOutput, TOTAL_ITERATIONS, LEARNING_RATE)
print("Training complete")

finalCost: float
testPredictions: np.ndarray

finalCost, testPredictions = test_network(testingSetInput, testingSetOutput, trainedParameters)
print("Testing Complete")

print(f"Testing Cost: {finalCost}")


# Plot the graphs

plt.figure(figsize=(10, 6))
plt.scatter(testTime, testingSetOutput.flatten(), label="Actual SOC", color="blue")
plt.scatter(testTime, testPredictions.flatten(), label="Predicted SOC", color="orange")

plt.xlabel("Time")
plt.ylabel("State of Charge (SOC)")
plt.title("Network Predictions vs Actual SOC (Testing Set)")
plt.legend()
plt.grid(True)
plt.savefig("testing_results.png", dpi=300, bbox_inches="tight")

print("Graph successfully saved")


# Save the parameters

weightOne, weightTwo, weightThree, weightFour, weightFive, biasOne, biasTwo, biasThree, biasFour, biasFive = trainedParameters
np.savez("trained_parameters_7901.npz", # 7901 is the total number of parameters
         weightOne=weightOne, weightTwo=weightTwo, weightThree=weightThree, weightFour=weightFour, weightFive=weightFive,
         biasOne=biasOne, biasTwo=biasTwo, biasThree=biasThree, biasFour=biasFour, biasFive=biasFive)

print("Parameters saved successfully")
