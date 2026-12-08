import numpy as np
import pandas as pd

def generate_battery_data() -> pd.DataFrame:
    # Creates battery data from mathematical functions.
    # This forms highly sanitised data (with random normal noise) so it is only used for testing purposes
    # Author: Jabir
    #
    # Output:
    #   data_frame: A pandas data frame containing the current, voltage, and temperature

    ARRAY_LENGTHS: int = 1000 # It will decide how long the graph arrays should

    # The graph arrays
    time_array: np.ndarray = np.linspace(0, 3600, ARRAY_LENGTHS)
    current_array: np.ndarray = np.ones(ARRAY_LENGTHS) * 1.5
    voltage_array: np.ndarray = np.linspace(4.2, 3, ARRAY_LENGTHS)
    temperature_array: np.ndarray = np.linspace(25, 30, ARRAY_LENGTHS)
    SOC_array: np.ndarray = np.linspace(100, 0, ARRAY_LENGTHS)

    # Adding noise
    # The noise should have a std deviation of no more than 10% of the change of the value
    # In the case of current, it should be no more than 10% of the constant current value

    current_array += np.random.normal(0, 0.05, ARRAY_LENGTHS)
    voltage_array += np.random.normal(0, 0.02, ARRAY_LENGTHS)
    temperature_array += np.random.normal(0, 0.1, ARRAY_LENGTHS)

    data_frame: pd.DataFrame = pd.DataFrame({'Voltage': voltage_array, 'Current': current_array, 'Temperature': temperature_array, 'SOC': SOC_array}, time_array)

    return data_frame

batteryDataFrame: pd.DataFrame = generate_battery_data()
batteryDataFrame.to_csv("battery_data_frame.csv", index=True)