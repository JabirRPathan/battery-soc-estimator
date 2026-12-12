import numpy as np
import pandas as pd

# Read the metadata csv file
metadataFrame: pd.DataFrame = pd.read_csv("data/nasa_raw/metadata.csv")

# Search for the rows that say discharge, and save the battery capacity and filename
for _, row_data in metadataFrame.iterrows():
    # row_data saves the information in the current row (eg: type = ..., filename = ..., etc)

    # Initialise the lists for the filenames and battery capacities
    filesToProcess: list[str] = []
    batCapacities: list[float] = []

    if row_data["type"] == 'discharge':
        filesToProcess.append(row_data["filename"])
        batCapacities.append(row_data["Capacity"])