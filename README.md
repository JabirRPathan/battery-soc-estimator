# Battery State of Charge (SOC) Estimator

A custom-built Feedforward Neural Network designed to estimate the State of Charge (SOC) of Lithium-ion batteries. This project processes over 7,000 raw discharge cycles from the NASA Battery Dataset and implements a complete machine learning pipeline—from data processing and custom backpropagation to inference—entirely from scratch using only NumPy and Pandas.

## Project Structure

* **`data_loader.py`**: Processes raw NASA CSV files, engineers time-series features (rolling means, derivatives), and consolidates them into a unified dataset.
* **`neural_network.py`**: The core engine. Contains custom implementations of forward propagation, backpropagation, Huber Loss, He weight initialization, and mini-batch gradient descent.
* **`train.py`**: Handles per-cycle data splitting to prevent data leakage, feature scaling, model training, and evaluation graph generation.
* **`predict.py`**: The inference script. Loads saved weights and scalers to predict the SOC of unseen battery cycles.
* **`data_generator.py`**: A utility script that generates synthetic battery data for initial testing and debugging.

## Key Engineering Decisions

### 1. From-Scratch Implementation
Unlike standard implementations that rely on PyTorch or TensorFlow, the neural network engine (`neural_network.py`) is built entirely using NumPy. This includes custom matrix multiplication for forward passes, manual chain-rule application for backpropagation, and a custom Huber Loss function to handle outliers better than standard Mean Squared Error.

### 2. Feature Engineering for "Memory"
Because a Feedforward Neural Network lacks internal memory, it struggles with the flat voltage plateau of Lithium-ion batteries (where a single voltage reading could correspond to multiple SOC levels). To solve this, I engineered two time-series features:
* **`Voltage_mean_10`**: A 10-step rolling average to provide recent voltage trend context.
* **`Delta_V`**: The first derivative of voltage to indicate the rate of discharge.

### 3. Preventing Data Leakage
Standard row-based random splitting causes data leakage, as rows from the same battery cycle end up in both the training and testing sets. To ensure the model generalizes to completely unseen batteries, the dataset is split by **Discharge Cycle ID** (80% of cycles for training, 20% for testing).

### 4. Scaler Consistency in Inference
To prevent the model from receiving distorted data during inference, the minimum and maximum values of the training set are saved alongside the model weights in a `.npz` file. The inference script uses these exact training statistics to scale new, unseen data.

## Results and Visualizations

### Parity Plot
![Parity Plot](parity_plot.png)
*The Parity Plot compares actual SOC against predicted SOC. The model shows high accuracy at the extremes (0% and 100% SOC) where voltage changes rapidly. The "bowtie" spread in the middle demonstrates the physical ambiguity of the flat voltage plateau, where the memory-less network regresses to the mean.*

### Discharge Curve
![Discharge Curve](discharge_curve.png)
*The Discharge Curve shows the model's predictions over time. The centerline of the predictions closely tracks the actual discharge curve, proving the network learned the global physics of the battery, despite the variance caused by the flat voltage region.*

## How to Run

1. **Generate the Dataset:**
   ```bash
   python data_loader.py
   ```
   *(This processes the raw NASA data and creates `data/processed/unified_battery_data.csv`)*

2. **Train the Model:**
   ```bash
   python train.py
   ```
   *(This trains the network, outputs the evaluation graphs, and saves the weights to `models/`)*

3. **Run Inference:**
   ```bash
   python predict.py
   ```
   *(This will prompt you to enter a specific Discharge Cycle number to test the model on unseen data)*

## Future Improvements

While feature engineering successfully mitigates the flat voltage plateau issue, the ultimate solution for this physics problem is to upgrade the architecture to a **Long Short-Term Memory (LSTM)** network. An LSTM's internal memory state would allow it to track the cumulative current flow over time (Coulomb counting), completely eliminating the uncertainty seen in the middle of the discharge curve.