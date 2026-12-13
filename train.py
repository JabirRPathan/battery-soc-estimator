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
TOTAL_EPOCHS: int = 50
LEARNING_RATE: float = 0.01
DATA_FILE_PATH: str = "data/processed/unified_battery_data.csv"

# Read the data frame from the CSV file and split the coloumns into the input and output arrays
batteryDataFrame: pd.DataFrame = pd.read_csv(DATA_FILE_PATH)
inputArray: np.ndarray = batteryDataFrame[["Voltage_measured", "Current_measured", "Temperature_measured", "Capacity"]].to_numpy()
outputArray: np.ndarray = batteryDataFrame[["SOC"]].to_numpy()

# Data fram formats the arrays as 1000 rows and 3/1 cols thus, transpose to give the format:
# features as rows and examples as cols
# Afterwards, scale the arrays
inputArray = array_scaler(np.transpose(inputArray))
outputArray = array_scaler(np.transpose(outputArray))

# Randomise the data set
shuffledIndex: np.ndarray = np.random.permutation(inputArray.shape[1])
inputArray = inputArray[:, shuffledIndex]
outputArray = outputArray[:, shuffledIndex]


# Split the arrays into training and testing sets
# First 80% are training and the rest are testing sets
trainingSetInput: np.ndarray = inputArray[:, 0:int(0.8*inputArray.shape[1])]
testingSetInput: np.ndarray = inputArray[:, int(0.8*inputArray.shape[1]):]
trainingSetOutput: np.ndarray = outputArray[:, 0:int(0.8*inputArray.shape[1])]
testingSetOutput: np.ndarray = outputArray[:, int(0.8*inputArray.shape[1]):]

# Call the training function

trainedParameters: tuple[np.ndarray, ...] = train_network(trainingSetInput, trainingSetOutput, TOTAL_EPOCHS, LEARNING_RATE)
print('Training Complete')

finalCost: float
testPredictions: np.ndarray

finalCost, testPredictions = test_network(testingSetInput, testingSetOutput, trainedParameters)
print('Testing Complete')

# Clip the predictions between 0 and 1
testPredictions = np.clip(testPredictions, 0.0, 1.0)

print(f"Testing Cost: {finalCost}")


# Plot the Graphs

# Flatten the two y-axis arrays
testingSetOutput = testingSetOutput.flatten()
testPredictions = testPredictions.flatten()

# Sort the arrays back into order using sorted index list to create a graph from 1.0 to 0
sortedOutputIndices: np.ndarray = np.argsort(testingSetOutput)
sortedPredictions: np.ndarray = testPredictions[sortedOutputIndices]
sortedTestOutput: np.ndarray = testingSetOutput[sortedOutputIndices]

# Create the parity plot
plt.figure(figsize=(8, 8))

plt.scatter(sortedTestOutput, sortedPredictions, alpha=0.2, color="blue", label="Test Predictions")
plt.plot([0, 1], [0, 1], color="red", linestyle="--", linewidth=2, label="Perfect Prediction (y=x)")

plt.xlim(0, 1)
plt.ylim(0, 1)
plt.xlabel("Actual SOC")
plt.ylabel("Predicted SOC")
plt.title("Parity Plot: Actual vs Predicted SOC")
plt.legend()
plt.grid(True)
plt.savefig("parity_plot.png", dpi=300, bbox_inches="tight")

print("Parity Plot Picture Saved")

# Create the discharge curve
xAxis = np.arange(len(sortedTestOutput))

plt.figure(figsize=(10, 6))

plt.plot(xAxis, sortedTestOutput[::-1], color="blue", label="Actual SOC")
plt.plot(xAxis, sortedPredictions[::-1], color="orange", label="Predicted SOC")

plt.xlabel("Discharge Progression")
plt.ylabel("State of Charge (SOC)")
plt.title("Actual vs Predicted SOC Discharge Curve")
plt.legend()
plt.grid(True)

plt.savefig("discharge_curve.png", dpi=300, bbox_inches="tight")

print("Discharge Curve Picture Saved")


# Save the Parameters

weightOne, weightTwo, weightThree, weightFour, weightFive, biasOne, biasTwo, biasThree, biasFour, biasFive = trainedParameters

np.savez("models/nasa_battery_model_30901.npz", 
         weightOne=weightOne, weightTwo=weightTwo, weightThree=weightThree, weightFour=weightFour, weightFive=weightFive, 
         biasOne=biasOne, biasTwo=biasTwo, biasThree=biasThree, biasFour=biasFour, biasFive=biasFive)

print("Parameters Saved")