from gymnasium.envs.registration import register

register(
    id="Gym_APSIM/Gym_APSIM-v0",
    entry_point="Gym_APSIM.envs:GymAPSIMEnv",
)
