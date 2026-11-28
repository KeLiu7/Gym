# Gym-APSIM

## Installation

### Step 0 - Environment setup
First, install .NET SDK 8.0 from https://dotnet.microsoft.com/en-us/download/dotnet/8.0 for building ApsimX.

With python and venv installed, create virtual environment for Gym-Apsim:
```
python3 -m venv .apsim_env
source .apsim_env/bin/activate
```

We use python version 3.10.18 for this project

### Step 1 - Install ApsimX

Build ApsimX from source by cloning our fork of its [repository](https://github.com/derringercj/ApsimX.git) to local computer:
```
git clone https://github.com/derringercj/ApsimX.git
```

After that, run the following command to build 
```
cd ApsimX
dotnet build
```

To access GUI of ApsimX, run
```
./bin/Debug/net8.0/ApsimNG
```

### Step 2 - Install Gym-APSIM
Clone this repository to local computer:
```
git clone https://github.com/derringercj/Gym_APSIM.git
```
Then install the Gym_APSIM package by running this command in the parent folder
```
pip install -e .
```
Followed by this command
```
pip install -r requirements-pytorch.txt
```
ensuring that we get the version of PyTorch2.7 that includes the wheel for CUDA12.8, enabling RTX5090 compatibility.

### Step 3 - Configuring Gym-APSIM
Gym_APSIM knows where to look for certain important directories such as APSIM installation via your computer's environment variables.
Make sure that the follow environment variables are set in your terminal instance. If possible, include them in your .bashrc file so 
the terminal always loads with them.
```
export APSIM_DIR="/path/to/ApsimX"
export TB_LOG_DIR="/path/to/tensorboard/logs/directory"
```
Note: The tensorboard logs directory should be inside the logging folder of the Gym_APSIM package

## Step 4 - Configuring APSIM Environment
Open GUI of ApsimX, click `Open APSIM File` and choose the file located at `ApsimX/Tests/Simulation/ZMQ-Sync/ZMQ-sync.apsimx`

There will be three simulations already in this file:
1. Test Simulation
2. Single-Year Oats Simulation in Qinghai
3. Multi-Year Maize Simulation in Iowa

Either of these simulations can be used to test the functionality of the Gym_APSIM package. To make them work:

1. Ensure the particular simulation you want to test is enabled and the others are disabled. 
2. Be sure to change the weather file to path to match where it is on your local machine (should be within Gym_APSIM package in folder titled "SampleWeatherFiles")
3. Expand the "Field" node, enable the following "Manager" Components and disable all others: "Manager", "Synchronizer", "ZMQ-SowingRule"
4. Manager components that do things besides irrigate, fertilize, and sow, may remain enabled (i.e. tillage).
5. It is possible that you're computer is missing GtkSourceView, preventing APSIM menus from displaying components properly. In this case, run the following command:
```
sudo apt-get install libgtksourceview-4-dev
```

If you're interested in applying Gym_APSIM to your own agricultural environment, simply drop it into the ZMQ-sync.apsimx file, drop in "Manager", "Synchronizer", and "ZMQ-SowingRule" components into your environment's field node, and disable components that complete overlapping tasks in your own simulation. Then, continue:

## Step 5 - Training
To train, run the following command (modify reward function accordingly, options available in `config.py`):
```
python dqn_training.py --reward_func all
```
Run `python dqn_training.py -h` to see what the arguments mean.

## Step 5.5 - Visualize Training
To visualize the training of an agent, we use tensorboard. To start tensorboard, run the following command from inside the envs directory of Gym_APSIM.
```
tensorboard --logdir=$TB_LOG_DIR
```
Tensorboard will then open on a local server, where you can view your training as it occurs. 

## Step 6 - Evaluating Trained Model
Evaluating the trained model is done through the model_evaluation.py script. There are two required arguments, the model path and the reward function. So an example of using this script would look like this.
```
python model_evaluation.py --model_path models/DQN-GymAPSIM-economic_profit-100eps.zip --reward_func economic profit
```
Once evaluation is finished the day by day values of the various state variables are saved in the experiment.json file, for further plotting

## Step 7 - Plotting Model Evaluation State
If you're interested in observing the state of the APSIM simulation day by day based on your model evaluation, you can use the eval_vis.py file to do this. 
```
python eval_vis.py
```
This runs the eval_vis file which will display a list of the possible state variables. The user will enter the values they want to observe in a comma separated list exactly as they are displayed in the list. The program will then display/save the graphs via matplotlib

## Updates (site-independent tooling)

- **Bundled simulation file**: `Gym_APSIM/apsim/ZMQ-sync.apsimx` is used by default (SWIMSetLowerBC disabled, `cumirrig` added to the Manager script, weather path relative to the file). Point `$APSIM_FILE` at another `.apsimx` to use a different site.
- **Episode mode**: `EPISODE_MODE=simulation` (default, one episode = the whole APSIM run) or `EPISODE_MODE=season` (one episode = one season, ending at harvest; the next episode continues the same run).
- **Extra observation features** (appended at the end of the observation): days after sowing, fertilizations this season, and whether fertilizing is allowed today.
- **Training arguments**: `python dqn_training.py --reward_func with_N_leaching --episodes 1000 --seed 1`
- **Baseline search**: `python baseline_search.py --reward_func with_N_leaching` runs a grid of fixed N rate × timing × irrigation-rule policies and writes `logging/baselines/baselines_<reward_func>.csv`, sorted by reward.
- **Plots**: `python plot_results.py --monitor <monitor.csv> --baselines <baselines.csv>` writes a training curve and a day-by-day evaluation figure to `logging/figures/`.
