import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import *

def main():
    # Retreving the experiment data from our json file
    with open("../logging/eval_logs/statedata.json", "r") as file:
        data = json.load(file)
    dataframe = pd.DataFrame(data)
    dataframe.set_index("Day", inplace=True)
    
    # Ensure that keys are entered exactly as you see them displayed
    print("\nPlease enter a comma separated list of any combination of the following state variables " \
    "that you would like to see plotted against the model evaluation simulation")
    print(f"Options: ")
    for key in dataframe.keys():
        print(key)

    # Grabbing user input, and creating a list from it using commas as the delimiter
    response = input()
    variables = response.split(", ")

    for variable in variables:
        has_lists = dataframe[variable].apply(lambda x: isinstance(x, list)).any()        
        # If the dataframe column stores lists
        if has_lists:
            # Depths at which each list item measures
            depths = ["0-150", "150-300", "300-600", "600-900", "900-1200", "1200-1500", "1500-1800"]
            fig, axs = plt.subplots(2, 4, figsize=(WIDTH, HEIGHT))
            fig.suptitle(f"{variable} by day at various depths")
            
            for i, axis in enumerate(axs.flat):
                if i == 7:
                    break
                values = dataframe[variable].apply(lambda x: x[i])
                axis.plot(dataframe.index, values)
                axis.set_title(f"{depths[i]}mm")
                
            axs[1, 3].set_visible(False)
            plt.show()
        # If the dataframe column does not store lists
        else:
            plt.figure(figsize=(WIDTH, HEIGHT))
            plt.plot(dataframe.index, dataframe[variable])
            plt.title(f"{variable} by day")
            plt.xlabel("Day")
            plt.ylabel(f"{variable} (in {STATE_UNITS[variable]})")
            plt.show()

if __name__ == '__main__':
    main()