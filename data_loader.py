import pandas as pd
import os

# Read the metadata csv file
metadataFrame: pd.DataFrame = pd.read_csv("data/nasa_raw/metadata.csv")

# Only select the entries with the type set to discharge
dischargeDataFrame: pd.DataFrame = metadataFrame[metadataFrame["type"] == 'discharge']
dischargeDataFrame["Capacity"] = pd.to_numeric(dischargeDataFrame["Capacity"], errors="coerce") # Turn the Capacity coloumn to numeric values
dischargeDataFrame = dischargeDataFrame[dischargeDataFrame["Capacity"] > 0]

# Save the filenames and battery capacities of these entries
filesToProcess: list[str] = dischargeDataFrame["filename"].tolist()
batCapacities: list[float] = dischargeDataFrame["Capacity"].tolist()

# Check to see if the unified data file exist from any previous runs
OUTPUT_FILE_PATH: str = "data/processed/unified_battery_data.csv"

os.makedirs("data/processed", exist_ok=True)
if os.path.exists(OUTPUT_FILE_PATH):
    os.remove(OUTPUT_FILE_PATH)

for x in range(len(filesToProcess)):
    # Load the file
    raw_data_frame: pd.DataFrame = pd.read_csv(f"data/nasa_raw/data/{filesToProcess[x]}")
    raw_data_frame["Capacity"] = batCapacities[x]

    # Calculate time difference between consecutive rows
    raw_data_frame["Delta_t"] = raw_data_frame['Time'].diff().fillna(0)

    # Calculate charge removed in this step
    # We use .abs() because discharge current is negative in this dataset
    raw_data_frame["Ah_step"] = (raw_data_frame['Current_measured'].abs() * raw_data_frame['Delta_t']) / 3600

    # Calculate cumulative charge removed up until the current road
    raw_data_frame["Cumulative_Ah"] = raw_data_frame["Ah_step"].cumsum()

    # Calculate SOC in the current row
    raw_data_frame["SOC"] = 1.0 - (raw_data_frame["Cumulative_Ah"] / raw_data_frame["Capacity"])

    # Clip SOC to ensure it stays between 0.0 and 1.0
    raw_data_frame["SOC"] = raw_data_frame["SOC"].clip(lower=0.0, upper=1.0)

    # Drop the columns we don't need for the neural network
    columns_to_drop = ["Time", "Current_load", "Voltage_load", "Delta_t", "Ah_step", "Cumulative_Ah"]
    raw_data_frame.drop(columns=columns_to_drop, inplace=True)

    if x == 0:
        raw_data_frame.to_csv(OUTPUT_FILE_PATH, mode="w", header=True, index=False)
    else:
        raw_data_frame.to_csv(OUTPUT_FILE_PATH, mode="a", header=False, index=False)