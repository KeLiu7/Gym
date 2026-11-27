from stable_baselines3.common.callbacks import BaseCallback

class EpisodeRewardCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self):
        infos = self.locals.get("infos") # 从局部变量字典中取出 infos列表(gym_apsim_env.py中GymAPSIMEnv类的属性), Monitorwrapper 会在每个 episode 结束时，向 info中添加一个 "episode"键
        if infos is not None and "episode" in infos[0]:
            episode_reward = infos[0]["episode"]["r"]
            self.logger.record("episode/reward", episode_reward)

            fert_used = infos[0]["nitrogen_input"]
            leaching = infos[0]["nitrogen_leaching"]
            irrigated = infos[0]["irrigation"]
            cum_yield = infos[0]["cumulative_yield"]

            self.logger.record("env/fert_used", fert_used)
            self.logger.record("env/N_leaching", leaching)
            self.logger.record("env/wat_irrigated", irrigated)
            self.logger.record("env/cum_yield", cum_yield)

            self.logger.dump(step=self.num_timesteps)
        return True

class EnvVariableCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self):
        pass