from setuptools import setup, find_packages

package_list = open("requirements.txt", "r").read().split("\n")

setup(
    name="Gym_APSIM",
    version="0.2",
    install_requires=package_list,
    packages=find_packages(),
    include_package_data=True,
    entry_points={
        'gymnasium.envs': [
            'GymAPSIM-v0=Gym_APSIM.envs:GymAPSIMEnv',
        ],
    }
)
