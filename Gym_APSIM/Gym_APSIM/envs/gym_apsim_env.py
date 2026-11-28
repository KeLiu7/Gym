# FIXME: Add proper minimum and maximum values to their corresponding arrays
import gymnasium as gym
import msgpack
import numpy as np

from gymnasium import spaces

from Gym_APSIM.envs.utils import send_command
from Gym_APSIM.envs.config import *

# 以列表形式返回、占 7 个位置的状态变量
LAYERED_KEYS = ('sw', 'NO3', 'ocarbon')
N_LAYERS = 7


def _new_info():
    return {
        "yield"             : 0,
        "nitrogen_input"    : 0,
        "irrigation"        : 0,
        "nitrogen_leaching" : 0,
        "cumulative_yield"  : 0,
        "fert_applied"      : 0,  # 本步实际施氮量 (经过 FertilizationRestrictions 之后)
        "irrig_applied"     : 0,  # 本步实际灌溉量
        "sim_finished"      : False,  # 整个 APSIM 模拟是否已结束
    }


class GymAPSIMEnv(gym.Env):
    metadata = {"render_modes": ["none"], "render_fps": 1}

    def __init__(self, render_mode=None, **kwargs):
        super().__init__()

        self.weights = kwargs.get("func_weights")
        self.socket = kwargs.get("APSIM_Socket")
        self.current_fertilizations = 0 # 当前季施肥次数
        self.day_of_year = 0 # 当前日序数
        self.crop_dead = False # 上一步作物是否已死亡
        self.das = 0 # 播后天数
        self.sim_active = False # APSIM 模拟是否正在进行 (一季一个回合时, 回合之间模拟不中断)
        self.last_state = np.zeros(STATE_DIM, dtype=np.float32)
        self.info = _new_info()

        # Defining the discrete action space of different possible actions as defined in config file
        self.action_space = spaces.Discrete(ACTION_DIM)

        min_var_values = np.full(STATE_DIM, -np.inf, dtype=np.float32)
        max_var_values = np.full(STATE_DIM, np.inf, dtype=np.float32)
        self.observation_space = spaces.Box(low=min_var_values, high=max_var_values, shape=(STATE_DIM,), dtype=np.float32)

    # 发送一个 get 请求并返回解码后的值 (APSIM 必须处于 paused 状态)
    def _get(self, key):
        send_command(self.socket, "get", [QUERY[key]])
        return msgpack.unpackb(self.socket.recv())

    # 发送一个 do 请求并读取回复
    def _do(self, args):
        send_command(self.socket, "do", args)
        self.socket.recv()

    def retrieve_state(self, socket=None):
        msg = self.socket.recv_string()

        if msg == "paused": # reach the end of one day
            state = np.zeros(shape=STATE_DIM, dtype=np.float32)
            index = 0

            # retrieve state according to specified state space
            for key in STATE_SPACE:
                reply = self._get(key)

                if key in LAYERED_KEYS:
                    if len(reply) < N_LAYERS:
                        raise ValueError(f"{QUERY[key]} 只有 {len(reply)} 层, 状态空间需要至少 {N_LAYERS} 层")
                    state[index:index + N_LAYERS] = reply[:N_LAYERS]
                    index += N_LAYERS
                    continue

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

                state[index] = reply
                index += 1
            return state
        elif msg == "finished": # simulation ended
            send_command(self.socket, "ok")
            return None
        else:
            raise RuntimeError(f"Failed to retrieve state, received {msg!r}")

    # 在观测末尾填入环境自己计算的特征 (见 config.EXTRA_FEATURES)
    def _fill_extras(self, state):
        base = STATE_DIM - len(EXTRA_FEATURES)
        values = {
            'das': self.das,
            'fert_count': self.current_fertilizations,
            'fert_allowed': float(fertilization_allowed(self.day_of_year, self.current_fertilizations)),
        }
        for k, name in enumerate(EXTRA_FEATURES):
            state[base + k] = values[name]
        return state

    # 等待 APSIM 开始一个新模拟 (connect), 并返回第一天的状态
    def _start_simulation(self):
        msg = self.socket.recv_string()
        if msg != "connect":
            raise RuntimeError(f"Failed to receive connect request, received {msg!r}")
        send_command(self.socket, "ok")

        self.current_fertilizations = 0
        self.crop_dead = False

        state = self.retrieve_state()
        if state is None:
            raise RuntimeError("Simulation finished immediately after connect")
        self.sim_active = True
        return state

    def reset(self, seed=None, options=None, **kwargs):
        super().reset(seed=seed)

        if self.sim_active:
            # 一季一个回合: 上一回合在收获日结束, 模拟还在继续, 推进到下一天
            send_command(self.socket, "resume")
            state = self.retrieve_state()
            if state is None:  # 恰好在这一天模拟结束
                self.sim_active = False
                state = self._start_simulation()
        else:
            # APSIM 每次开始一个新模拟时会发送 connect
            state = self._start_simulation()

        self.info = _new_info()

        # 查询真实日序数和播后天数, 供施肥窗口判断和观测使用
        self.day_of_year = self._get('day')
        self.das = self._get('das')
        state = self._fill_extras(state)
        self.last_state = state

        return state, dict(self.info)

    def step(self, action):
        w1, w2, w3, w4 = self.weights

        if INC_IRRIGATION == True:
            fert, irrig = ACTIONS_W_IRRIGATION[action]
        else:
            fert, irrig = ACTIONS_NO_IRRIGATION[action], 0

        # fertilization
        self._do(["addFertiliser", "amount", fert, "type", "NO3n"])
        if fert != 0:
            self.current_fertilizations += 1

        # irrigation
        if INC_IRRIGATION == True:
            self._do(["applyIrrigation", "amount", irrig])

        # Logging actions taken to track resource usage
        self.info["nitrogen_input"] += fert
        self.info["irrigation"] += irrig
        self.info["fert_applied"] = fert
        self.info["irrig_applied"] = irrig

        # get next state and reset necessary variables
        send_command(self.socket, "resume")

        next_state = self.retrieve_state()
        reward = 0
        terminated, truncated = False, False
        self.info['yield'] = 0
        self.info['sim_finished'] = False

        # simulation has not yet ended
        if next_state is not None:
            self.day_of_year = self._get('day')

            # calculate reward function in https://www.ijcai.org/proceedings/2023/0691.pdf
            N_l = self._get('tleach')
            self.info["nitrogen_leaching"] += N_l

            reward = - w2 * fert - w3 * irrig - w4 * N_l

            ready = self._get('ready')       # readiness for harvesting
            is_alive = self._get('isAlive')  # whether crop is alive
            das = self._get('das')           # days after sowing
            self.das = das

            # 作物死亡 = 本季结束: 重置施肥次数, 否则计数会带到下一季, 导致下一季无法施肥
            # 只在"存活 -> 死亡"那一天重置一次, 避免死亡后每天都能重新施肥
            crop_dead = das > 0 and not is_alive
            if crop_dead and not self.crop_dead:
                self.current_fertilizations = 0
            self.crop_dead = crop_dead

            if ready: # ready to be harvested
                crop_yield = self._get('weight') * 10 # g/m2 -> kg/ha
                self.info['yield'] = crop_yield
                self.info["cumulative_yield"] += crop_yield

                # harvest. "do" 命令在暂停状态下直接执行, 不需要额外 resume
                self._do(["harvestCrop", "cropName", CROP_MODEL])

                self.current_fertilizations = 0
                reward += w1 * self.info['yield']

                # 一季一个回合: 收获即回合结束 (下一回合由 reset() 接着推进模拟)
                if EPISODE_MODE == "season":
                    terminated = True

            # 作物死亡时不截断回合: 模拟仍在继续, 死亡已通过"没有产量奖励"体现。
            # 在这里截断会让 reset() 在 APSIM 未结束时等待 connect, 导致 ZMQ 状态错误。

            next_state = self._fill_extras(next_state)
            self.last_state = next_state
        else: # simulation ended by itself
            next_state = self.last_state.copy()
            terminated = True
            self.sim_active = False
            self.info['sim_finished'] = True

        return next_state, reward, terminated, truncated, dict(self.info)

    def render(self):
        pass
