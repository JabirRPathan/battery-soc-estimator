import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from neural_network import train_network, test_network


# Data Handling and Setup

# Constants
TOTAL_EPOCHS: int = 50
LEARNING_RATE: float = 0.01
DATA_FILE_PATH: str = "data/processed/unified_battery_data.csv"

# Read the data frame from the CSV file
batteryDataFrame: pd.DataFrame = pd.read_csv(DATA_FILE_PATH)
uniqueIDs: np.ndarray = batteryDataFrame["Discharge_Number"].unique()


# Randomise the data set based on the cycels and split the frame
np.random.shuffle(uniqueIDs)
trainIDs: np.ndarray = uniqueIDs[:int(len(uniqueIDs) * 0.8)]
testIDs: np.ndarray = uniqueIDs[int(len(uniqueIDs) * 0.8):]
trainDataFrame: pd.DataFrame = batteryDataFrame[batteryDataFrame["Discharge_Number"].isin(trainIDs)]
testDataFrame: pd.DataFrame = batteryDataFrame[batteryDataFrame["Discharge_Number"].isin(testIDs)]

# Read the inputs and output coloumn
trainingSetInput: np.ndarray = trainDataFrame[["Voltage_measured", "Current_measured", "Temperature_measured", "Capacity", "Voltage_mean_50", "Voltage_mean_10", "Delta_V"]].to_numpy()
trainingSetOutput: np.ndarray = trainDataFrame[["SOC"]].to_numpy()
testingSetInput: np.ndarray = testDataFrame[["Voltage_measured", "Current_measured", "Temperature_measured", "Capacity", "Voltage_mean_50", "Voltage_mean_10", "Delta_V"]].to_numpy()
testingSetOutput: np.ndarray = testDataFrame[["SOC"]].to_numpy()

# Transpose the arrays
trainingSetInput = np.transpose(trainingSetInput)
trainingSetOutput = np.transpose(trainingSetOutput)
testingSetInput = np.transpose(testingSetInput)
testingSetOutput = np.transpose(testingSetOutput)

# Scale the input arrays based on the training data
trainInputMin: np.ndarray = np.min(trainingSetInput, axis=1, keepdims=True)
trainInputMax: np.ndarray = np.max(trainingSetInput, axis=1, keepdims=True)

trainingSetInput = (trainingSetInput - trainInputMin) / (trainInputMax - trainInputMin)
testingSetInput = (testingSetInput - trainInputMin) / (trainInputMax - trainInputMin)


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

slope, intercept = np.polyfit(sortedTestOutput, sortedPredictions, 1)
best_fit_line = slope * sortedTestOutput + intercept

plt.scatter(sortedTestOutput, sortedPredictions, alpha=0.2, color="blue", label="Test Predictions")
plt.plot(sortedTestOutput, best_fit_line, color="green", linewidth=2, label="Line of Best Fit")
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

plt.plot(xAxis, sortedPredictions[::-1], color="orange", label="Predicted SOC")
plt.plot(xAxis, sortedTestOutput[::-1], color="blue", label="Actual SOC")


plt.xlabel("Discharge Progression")
plt.ylabel("State of Charge (SOC)")
plt.title("Actual vs Predicted SOC Discharge Curve")
plt.legend()
plt.grid(True)

plt.savefig("discharge_curve.png", dpi=300, bbox_inches="tight")

print("Discharge Curve Picture Saved")


# Save the Parameters

weightOne, weightTwo, weightThree, weightFour, weightFive, biasOne, biasTwo, biasThree, biasFour, biasFive = trainedParameters

np.savez("models/nasa_battery_model_50689.npz", 
         trainInputMax = trainInputMax, trainInputMin =trainInputMin,
         weightOne=weightOne, weightTwo=weightTwo, weightThree=weightThree, weightFour=weightFour, weightFive=weightFive, 
         biasOne=biasOne, biasTwo=biasTwo, biasThree=biasThree, biasFour=biasFour, biasFive=biasFive)

print("Parameters Saved")