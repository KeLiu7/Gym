# FIXME: Add proper minimum and maximum values to their corresponding arrays
# FIXME: Add current fertilizations value to info for consistency 
import gymnasium as gym
import numpy as np

from gymnasium import spaces

from Gym_APSIM.envs.utils import *
from Gym_APSIM.envs.config import *
from Gym_APSIM.envs.dqn_training import *
class GymAPSIMEnv(gym.Env):
    metadata = {"render_modes": ["none"], "render_fps": 1}

    def __init__(self, render_mode=None, **kwargs):
        # Calling constructor of the superclass
        super().__init__()

        self.weights = kwargs.get("func_weights")
        self.socket = kwargs.get("APSIM_Socket")
        self.current_fertilizations = 0 # 当前施肥次数
        self.day_of_year = 0 # 当前日序数
        
        self.info = {            
                "yield"             : 0,
                "nitrogen_input"    : 0,
                "irrigation"        : 0,
                "nitrogen_leaching" : 0,
                "cumulative_yield"  : 0,
            }

        # Defining the discrete action space of different possible actions as defined in config file
        self.action_space = spaces.Discrete(ACTION_DIM)

        # Defining arrays to store the minimum and maximum values for each state variable, then defining the observation space as a vector of size STATE_SPACE
        min_var_values = np.full(STATE_DIM, -np.inf, dtype=np.float32)
        max_var_values = np.full(STATE_DIM, np.inf, dtype=np.float32)

        self.observation_space = spaces.Box(low=min_var_values, high=max_var_values, shape=(STATE_DIM,), dtype=np.float32)
    
    def retrieve_state(self, socket):
        msg = self.socket.recv_string()

        if msg == "paused": # reach the end of one day
            state = np.zeros(shape=STATE_DIM, dtype=np.float32)
            index = 0

            # retrieve state according to specified state space
            for key in STATE_SPACE:
                send_command(socket, "get", [QUERY[key]])
                reply = msgpack.unpackb(socket.recv())

                if key == 'nstres' or key == 'swfac':
                    reply = 1 - reply
                if key == 'grnwt':
                    reply = reply * 10 # g/m2 -> kg/ha
                if key == 'trnu':
                    reply = reply * -1 # uptake is reported as a change
                if key == 'topwt':
                    reply = 10 * reply # g/m2 -> kg/ha
                if key == 'vstage' and np.isinf(reply):
                    reply = -1
                # This can be made more streamlined
                # If reply type is a list iterate over the list
                if key == 'sw' or key == 'NO3' or key == 'ocarbon':
                    i = 0
                    while i < 7:
                        state[index] = reply[i]
                        index += 1
                        i += 1
                    continue

                state[index] = reply
                index += 1
            return state
        elif msg == "finished": # simulation ended
            send_command(socket, "ok")
            return None
        else:
            raise Exception("Failed to retrieve state")


    def reset(self, seed=None, options=None, **kwargs):
        # Retrieve message from socket
        try:
            msg = self.socket.recv_string()
        finally:
            # If the response received was connect, respond with ok
            if msg == "connect":
                send_command(self.socket, "ok")
            else:
                raise Exception("Failed to receive connect request")

            # Retreive initial state and return
            self.info = {            
                "yield"             : 0,
                "nitrogen_input"    : 0,
                "irrigation"        : 0,
                "nitrogen_leaching" : 0,
                "cumulative_yield"  : 0,
            }

            self.day_of_year = 0
            self.current_fertilizations = 0
            state = self.retrieve_state(self.socket)
            
            return state, self.info
    
    def step(self, action):
        w1, w2, w3, w4 = self.weights

        # If our agent includes irrigation in its action space
        if INC_IRRIGATION == True:
            # fertilization
            send_command(self.socket, "do", ["addFertiliser", "amount", ACTIONS_W_IRRIGATION[action][0], "type", "NO3n"])
            _ = self.socket.recv()

            # If non-zero amount of fertilizer is applied, update local variable
            if ACTIONS_W_IRRIGATION[action][0] != 0:
                self.current_fertilizations += 1
            
            # irrigation
            send_command(self.socket, "do", ["applyIrrigation", "amount", ACTIONS_W_IRRIGATION[action][1]])
            _ = self.socket.recv()

            # Logging actions taken to track resource usage
            self.info["nitrogen_input"] += ACTIONS_W_IRRIGATION[action][0]
            self.info["irrigation"] += ACTIONS_W_IRRIGATION[action][1]
        
        # If irrigation is not included in our agent actions space
        else:
            # fertilization
            send_command(self.socket, "do", ["addFertiliser", "amount", ACTIONS_NO_IRRIGATION[action], "type", "NO3n"])
            _ = self.socket.recv()

            if ACTIONS_NO_IRRIGATION[action] != 0:
                self.current_fertilizations += 1

            self.info["nitrogen_input"] += ACTIONS_NO_IRRIGATION[action]

        # get next state and reset necessary variables
        send_command(self.socket, "resume")

        next_state = self.retrieve_state(self.socket)
        reward = 0
        terminated, truncated = False, False
        self.info['yield'] = 0

        # simulation has not yet ended
        if next_state is not None:
            send_command(self.socket, "get", [QUERY["day"]])
            self.day_of_year = msgpack.unpackb(self.socket.recv())

            # calculate reward function in https://www.ijcai.org/proceedings/2023/0691.pdf
            send_command(self.socket, "get", [QUERY['tleach']])
            N_l = msgpack.unpackb(self.socket.recv())

            self.info["nitrogen_leaching"] += N_l

            
            # calculate reward
            if INC_IRRIGATION == True:
                reward = - w2 * ACTIONS_W_IRRIGATION[action][0]\
                        - w3 * ACTIONS_W_IRRIGATION[action][1]\
                        - w4 * N_l
            else:
                reward = - w2 * ACTIONS_NO_IRRIGATION[action]\
                        - w3 * 0\
                        - w4 * N_l

            # get readiness for harvesting
            send_command(self.socket, "get", [QUERY['ready']])
            ready = msgpack.unpackb(self.socket.recv())

            # check whether crop is alive
            send_command(self.socket, "get", [QUERY['isAlive']])
            is_alive = msgpack.unpackb(self.socket.recv())

            # get the number of days after sowing
            send_command(self.socket, "get", [QUERY['das']])
            das = msgpack.unpackb(self.socket.recv())
            
            if ready: # ready to be harvested
                # get grain weight and log our yield
                send_command(self.socket, "get", [QUERY['weight']])
                crop_yield = msgpack.unpackb(self.socket.recv()) * 10
                self.info['yield'] = crop_yield # g/m2 -> kg/ha
                self.info["cumulative_yield"] += crop_yield # g/m2 -> kg/ha

                # harvest
                send_command(self.socket, "do", ["harvestCrop", "cropName", CROP_MODEL])
                _ = self.socket.recv()

                # After harvesting our crop, we can reset the amount of alotted fertilizations
                self.current_fertilizations = 0

                # calculate reward
                reward += w1 * self.info['yield']

                send_command(self.socket, 'resume')
                _ = self.socket.recv()
            elif das > 0 and not is_alive: # crop is dead
                truncated = True
            
        else: # simulation ended by itself
            next_state = [0] * STATE_DIM
            terminated = True
        
        return next_state, reward, terminated, truncated, self.info
    
    def render(self):
            pass
        
