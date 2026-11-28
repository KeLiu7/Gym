import gymnasium as gym

from Gym_APSIM.envs.config import *

class FertilizationRestrictions(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)

    # Two cases to handle: Action space including irrigation and action space without
    def action(self, action):
        # 施肥次数已用完或不在施肥窗口内时不施肥, 只保留灌溉部分
        allowed = fertilization_allowed(self.env.get_wrapper_attr("day_of_year"),
                                        self.env.get_wrapper_attr("current_fertilizations"))
        if not allowed:
            if INC_IRRIGATION:
                return action % N_IRRIG_LEVELS
            else:
                return 0

        return action
