import numpy as np
import pandas as pd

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

def linear_step_calculator(current_layer: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    # Calculates the linear array for the next layer in the neural network in the forward pass.
    # WARNING: It is your job to input dimensionally consistent matrices.
    #
    # Input:
    #   current_layer: Activation array of the current layer
    #   weight: Array of weights to multiply the input layer by
    #   bias: Array of the bias to add to the multiplied matrices
    #
    # Output:
    #   linear_array: Linear stepped array of the next layer
    #
    # Author: Jabir

    return weight @ current_layer + bias

def ReLU(X: np.ndarray) -> np.ndarray:
    # Wrapper of the np.maximum function to make my code more readable
    return np.maximum(0, X)

def calculate_huber_loss(prediction: np.ndarray, reference: np.ndarray, threshold: float) -> float:
    # Applies mean absolute error to errors above the threshold.
    # Applies mean squared error to errors below the threshold.
    #
    # Input:
    #   prediction: Input array where the loss has to be applied
    #   reference: Reference array of the desired values
    #   threshold: The threshold to check the values againsts
    #
    # Output:
    #   mean_cost: Average cost of the network
    #
    # Author: Jabir

    error: np.ndarray = prediction - reference
    error = np.abs(error)
    loss: np.ndarray = np.where(error > threshold, threshold*(error - 0.5*threshold), 0.5*(error**2))

    return np.mean(loss)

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

# Weights and biases initialisation
weightOne: np.ndarray = np.random.randn(5,3) * 0.01
weightTwo: np.ndarray = np.random.randn(5,5) * 0.01
weightThree: np.ndarray = np.random.randn(5,5) * 0.01
weightFour: np.ndarray = np.random.randn(5,5) * 0.01
weightFive: np.ndarray = np.random.randn(1,5) * 0.01

biasOne: np.ndarray = np.zeros((5,1))
biasTwo: np.ndarray = np.zeros((5,1))
biasThree: np.ndarray = np.zeros((5,1))
biasFour: np.ndarray = np.zeros((5,1))
biasFive: np.ndarray = np.zeros((1,1))

# Calculate the linear steps
linOne: np.ndarray = linear_step_calculator(trainingSetInput, weightOne, biasOne)
actOne: np.ndarray = ReLU(linOne)
linTwo: np.ndarray = linear_step_calculator(actOne, weightTwo, biasTwo)
actTwo: np.ndarray = ReLU(linTwo)
linThree: np.ndarray = linear_step_calculator(actTwo, weightThree, biasThree)
actThree: np.ndarray = ReLU(linThree)
linFour: np.ndarray = linear_step_calculator(actThree, weightFour, biasFour)
actFour: np.ndarray = ReLU(linFour)
#Final step in a linear step only, no activation function needed
actFive: np.ndarray = linear_step_calculator(actFour, weightFive, biasFive)