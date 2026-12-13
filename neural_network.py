import numpy as np

def linear_step_calculator(current_layer: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    # Calculates the linear array for the next layer in the neural network in the forward pass.
    # WARNING: It is your job to input dimensionally consistent matrices.
    #
    # Input:
    #   current_layer: Activation array of the current layer
    #   weight: Array of weights to multiply the input layer by
    #   bias: Array of the bias to add to the multiplied matrices
    #
    # Output: Linear stepped array of the next layer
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
    # Output: Average cost of the network
    #
    # Author: Jabir

    error: np.ndarray = prediction - reference
    abs_error = np.abs(error)
    loss: np.ndarray = np.where(abs_error > threshold, threshold*(abs_error - 0.5*threshold), 0.5*(error**2))

    return float(np.mean(loss))

def calculate_huber_loss_derivative(prediction: np.ndarray, reference: np.ndarray, threshold: float) -> np.ndarray:
    # Applies mean absolute error to errors above the threshold.
    # Applies mean squared error to errors below the threshold.
    #
    # Input:
    #   prediction: Input array where the loss has to be applied
    #   reference: Reference array of the desired values
    #   threshold: The threshold to check the values againsts
    #
    # Output: Array of the derivative of huber loss
    #
    # Author: Jabir

    error: np.ndarray = prediction - reference

    # Divide the gradient array by the number of examples
    return (np.where(np.abs(error) > threshold, threshold*np.sign(error), error))/prediction.shape[1]

def ReLU_derivative(X: np.ndarray) -> np.ndarray:
    # Finds the derivative of the elements in an array for the activation function ReLU

    return np.where(X > 0, 1, 0)

def weight_gradient_calculator(lin_step_grad: np.ndarray, act: np.ndarray) -> np.ndarray:
    # Returns the weight gradient array for a given linear step gradient and activation array
    # WARNING: It is your job to keep the dimensions consistent
    #
    # Inputs:
    #   lin_step_grad: The linear step gradient array
    #   act: The activation array
    #
    # Output: The multiplication of the lin_step * transpose(act)
    #
    # Author: Jabir

    return lin_step_grad @ np.transpose(act)

def bias_gradient_calculator(lin_step_grad: np.ndarray) -> np.ndarray:
    # Returns the bias gradient array for a given linear step gradient array
    # WARNING: It is your job to keep the dimensions consistent
    #
    # Input:
    #   lin_step_grad: The linear step gradient array
    #
    # Output: the bias gradient array
    #
    # Author: Jabir

    return np.sum(lin_step_grad, axis=1, keepdims=True)

def linear_step_gradient_calculator(current_lin_step: np.ndarray, infront_lin_step_grad: np.ndarray, weight: np.ndarray) -> np.ndarray:
    # Returns the gradient for a linear step
    # WARNING: Keep dimensions consistent and it only works if the activation function inbetween was ReLU
    #
    # Input:
    #   current_lin_step: Array of the linear step for which you want the gradient of
    #   infront_lin_step_grade: Gradient array of the linear step infront of the target array
    #   weight: Array of the weights in between the layers
    #
    # Output: linear step gradient for the target linear step
    #
    # Author: Jabir

    return (np.transpose(weight) @ infront_lin_step_grad) * ReLU_derivative(current_lin_step)

# Constants
HUBER_LOSS_THRESHOLD: float = 1
HIDDEN_LAYER_SIZE: int = 128
BATCH_SIZE: int = 1024


# NN's Engine
def train_network(training_input: np.ndarray, training_output: np.ndarray, total_epochs: int, learning_rate: float) -> tuple[np.ndarray, ...]:
    # Takes the training set and the corresponding output set, and trains the network for a specified number of epochs
    # using a specified learning rate.
    # WARNING: It is your job to keep the arrays dimensionally consistent
    #
    # Inputs:
    #   training_input: Array of input training data set (dimensions: input features * number of examples)
    #   training_output: Array of output training data set (dimensions: output neuron * number of examples)
    #   total_iterations: Number of iteration the training should be done for
    #   learning_rate: By how much should the parameters change every pass
    #
    # Output: tuple of the tuned parameters
    #
    # Author: Jabir

    # Weights and biases initialisation

    num_of_examples: int = training_input.shape[1]
    num_of_input_features: int = training_input.shape[0]
    num_of_output_neurons: int = training_output.shape[0]

    # Use He initialisation for the weights array
    weightOne: np.ndarray = np.random.randn(HIDDEN_LAYER_SIZE,num_of_input_features) * np.sqrt(2.0/num_of_input_features)
    weightTwo: np.ndarray = np.random.randn(HIDDEN_LAYER_SIZE,HIDDEN_LAYER_SIZE) * np.sqrt(2.0/HIDDEN_LAYER_SIZE)
    weightThree: np.ndarray = np.random.randn(HIDDEN_LAYER_SIZE,HIDDEN_LAYER_SIZE) * np.sqrt(2.0/HIDDEN_LAYER_SIZE)
    weightFour: np.ndarray = np.random.randn(HIDDEN_LAYER_SIZE,HIDDEN_LAYER_SIZE) * np.sqrt(2.0/HIDDEN_LAYER_SIZE)
    weightFive: np.ndarray = np.random.randn(num_of_output_neurons,HIDDEN_LAYER_SIZE) * np.sqrt(2.0/HIDDEN_LAYER_SIZE)

    biasOne: np.ndarray = np.zeros((HIDDEN_LAYER_SIZE,1))
    biasTwo: np.ndarray = np.zeros((HIDDEN_LAYER_SIZE,1))
    biasThree: np.ndarray = np.zeros((HIDDEN_LAYER_SIZE,1))
    biasFour: np.ndarray = np.zeros((HIDDEN_LAYER_SIZE,1))
    biasFive: np.ndarray = np.zeros((num_of_output_neurons,1))

    for epoch in range(total_epochs):

        batch_number: int = 1 # This number will be used to track the cost
        for start_index in range(0, num_of_examples, BATCH_SIZE):

            end_index = min(start_index + BATCH_SIZE, num_of_examples) # prevents end_index from being out of bounds

            # Create batch inputs and outputs

            batch_input: np.ndarray = training_input[:, start_index:end_index]
            batch_output: np.ndarray = training_output[:, start_index:end_index]
            # Forward Propagation

            # Calculate the linear steps
            linOne: np.ndarray = linear_step_calculator(batch_input, weightOne, biasOne)
            actOne: np.ndarray = ReLU(linOne)
            linTwo: np.ndarray = linear_step_calculator(actOne, weightTwo, biasTwo)
            actTwo: np.ndarray = ReLU(linTwo)
            linThree: np.ndarray = linear_step_calculator(actTwo, weightThree, biasThree)
            actThree: np.ndarray = ReLU(linThree)
            linFour: np.ndarray = linear_step_calculator(actThree, weightFour, biasFour)
            actFour: np.ndarray = ReLU(linFour)
            #Final step in a linear step only, no activation function needed
            actFive: np.ndarray = linear_step_calculator(actFour, weightFive, biasFive)


            # Check the cost every 100 batches
            
            if ((epoch % (int(total_epochs//10)) == 0) or (epoch == total_epochs - 1)) and ((batch_number % 100 == 0) or (end_index == num_of_examples)):
                print(f"Epoch: {epoch} | Batch: {batch_number} | Cost: {calculate_huber_loss(actFive, batch_output, HUBER_LOSS_THRESHOLD)}")


            # Back Propagation

            linFiveGrad: np.ndarray = calculate_huber_loss_derivative(actFive, batch_output, HUBER_LOSS_THRESHOLD)
            weightFiveGrad: np.ndarray = weight_gradient_calculator(linFiveGrad, actFour)
            biasFiveGrad: np.ndarray = bias_gradient_calculator(linFiveGrad)

            linFourGrad: np.ndarray = linear_step_gradient_calculator(linFour, linFiveGrad, weightFive)
            weightFourGrad: np.ndarray = weight_gradient_calculator(linFourGrad, actThree)
            biasFourGrad: np.ndarray = bias_gradient_calculator(linFourGrad)

            linThreeGrad: np.ndarray = linear_step_gradient_calculator(linThree, linFourGrad, weightFour)
            weightThreeGrad: np.ndarray = weight_gradient_calculator(linThreeGrad, actTwo)
            biasThreeGrad: np.ndarray = bias_gradient_calculator(linThreeGrad)

            linTwoGrad: np.ndarray = linear_step_gradient_calculator(linTwo, linThreeGrad, weightThree)
            weightTwoGrad: np.ndarray = weight_gradient_calculator(linTwoGrad, actOne)
            biasTwoGrad: np.ndarray = bias_gradient_calculator(linTwoGrad)

            linOneGrad: np.ndarray = linear_step_gradient_calculator(linOne, linTwoGrad, weightTwo)
            weightOneGrad: np.ndarray = weight_gradient_calculator(linOneGrad, batch_input)
            biasOneGrad: np.ndarray = bias_gradient_calculator(linOneGrad)


            # Update Parameters

            # Updating the weights
            weightOne -= weightOneGrad * learning_rate
            weightTwo -= weightTwoGrad * learning_rate
            weightThree -= weightThreeGrad * learning_rate
            weightFour -= weightFourGrad * learning_rate
            weightFive -= weightFiveGrad * learning_rate

            # Updating the biases
            biasOne -= biasOneGrad * learning_rate
            biasTwo -= biasTwoGrad * learning_rate
            biasThree -= biasThreeGrad * learning_rate
            biasFour -= biasFourGrad * learning_rate
            biasFive -= biasFiveGrad * learning_rate

            # Update the batch number
            batch_number += 1

    return weightOne, weightTwo, weightThree, weightFour, weightFive, biasOne, biasTwo, biasThree, biasFour, biasFive


# NN's test bench
def test_network(testing_input: np.ndarray, testing_output: np.ndarray, parameters: tuple[np.ndarray, ...]) -> tuple[float, np.ndarray]:
    # Takes the testing data sets as arrays along with the updated parameters
    # and gives the cost of the network without doing any further back propagation
    # WARNING: Your job to keep the dimensions consistent
    # 
    # Inputs:
    #   testing_input: An array of the input testing data
    #   testing_output: An array of the output testing data
    #   parameters: A tuple containing the update parameters (WARNING: tuple should be formatted with all the weights then all the bias IN ORDER)
    #
    # Output: The mean cost of the network with the training data
    #
    # Author: Jabir


    # Parse the parameter tuple
    weightOne, weightTwo, weightThree, weightFour, weightFive, biasOne, biasTwo, biasThree, biasFour, biasFive = parameters


    # Forward Propagation
    
    # Calculate the linear steps
    linOne: np.ndarray = linear_step_calculator(testing_input, weightOne, biasOne)
    actOne: np.ndarray = ReLU(linOne)
    linTwo: np.ndarray = linear_step_calculator(actOne, weightTwo, biasTwo)
    actTwo: np.ndarray = ReLU(linTwo)
    linThree: np.ndarray = linear_step_calculator(actTwo, weightThree, biasThree)
    actThree: np.ndarray = ReLU(linThree)
    linFour: np.ndarray = linear_step_calculator(actThree, weightFour, biasFour)
    actFour: np.ndarray = ReLU(linFour)
    #Final step in a linear step only, no activation function needed
    actFive: np.ndarray = linear_step_calculator(actFour, weightFive, biasFive)

    return calculate_huber_loss(actFive, testing_output, HUBER_LOSS_THRESHOLD), actFive