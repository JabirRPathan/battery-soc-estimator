import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from neural_network import test_network

# Load the model data
modelData = np.load("models/nasa_battery_model_50689.npz")
trainInputMax: np.ndarray = modelData["trainInputMax"] 
trainInputMin: np.ndarray = modelData["trainInputMin"]
weightOne: np.ndarray = modelData["weightOne"]
weightTwo: np.ndarray = modelData["weightTwo"]
weightThree: np.ndarray = modelData["weightThree"]
weightFour: np.ndarray = modelData["weightFour"]
weightFive: np.ndarray = modelData["weightFive"]
biasOne: np.ndarray = modelData["biasOne"]
biasTwo: np.ndarray = modelData["biasTwo"]
biasThree: np.ndarray = modelData["biasThree"]
biasFour: np.ndarray = modelData["biasFour"]
biasFive: np.ndarray = modelData["biasFive"]

# Load the data frame and extract the 
unifiedData: pd.DataFrame = pd.read_csv("data/processed/unified_battery_data.csv")
dischargeCycle: int = int(input("Which discharge cycle do you want to select: "))
selectedDataFrame: pd.DataFrame = unifiedData[unifiedData["Discharge_Number"] == dischargeCycle]

inputFeatures: np.ndarray = selectedDataFrame[["Voltage_measured", "Current_measured", "Temperature_measured", "Capacity", "Voltage_mean_10", "Delta_V", "Voltage_mean_50"]].to_numpy()
inputFeatures = np.transpose(inputFeatures)
#Scale the input
inputFeatures: np.ndarray = (inputFeatures - trainInputMin) / (trainInputMax - trainInputMin)

actualSOC: np.ndarray = np.transpose(selectedDataFrame[["SOC"]].to_numpy())


# Run the forward pass
parameters: tuple[np.ndarray, ...] = (weightOne, weightTwo, weightThree, weightFour, weightFive, biasOne, biasTwo, biasThree, biasFour, biasFive)

finalCost: float
predictions: np.ndarray
finalCost, predictions = test_network(inputFeatures, actualSOC, parameters)


# Plot the results

xAxis: np.ndarray = np.arange(len(selectedDataFrame))
clippedPrediction: np.ndarray = np.clip(predictions, 0.0, 1.0)

plt.figure(figsize=(10, 6))
plt.plot(xAxis, clippedPrediction.flatten(), color="orange", label="Predicted Soc")
plt.plot(xAxis, actualSOC.flatten(), color="blue", label="Actual SOC")

plt.xlabel("Discharge Progression (Time Steps)")
plt.ylabel("State of Charge (SOC)")

plt.title(f"Inference on Discharge Cycle {dischargeCycle}") 
plt.legend()
plt.grid(True)

plt.savefig(f"inference_cycle_{dischargeCycle}.png", dpi=300, bbox_inches="tight")
plt.show()
print(f"Inference Cost for Cycle {dischargeCycle}: {finalCost}")