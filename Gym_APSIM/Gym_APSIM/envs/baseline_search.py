"""
固定管理方案的网格搜索, 用来给强化学习找对照基线。

每个方案在整个 APSIM 模拟上跑一遍 (使用与训练相同的奖励函数、动作空间和 FertilizationRestrictions),
结果按总奖励从高到低写入 logging/baselines/baselines_<reward_func>.csv。

方案由三部分组成:
  - 每次施氮量: 动作空间里的施氮档位 (ACTIONS_W_IRRIGATION / ACTIONS_NO_IRRIGATION)
  - 施肥时间: 播后第几天施 (das), 可以多次, 例如 "1" 或 "1,30"
  - 灌溉: 不灌溉, 或者作物生长期内水分胁迫 (1 - Fw) 超过阈值时灌一次固定量

用法:
  python baseline_search.py --reward_func with_N_leaching
  python baseline_search.py --reward_func with_N_leaching --timings 1 1,30 1,45 --irrig_thresholds none 0.2 0.4
"""
import argparse
import csv
import itertools
import os

import gymnasium as gym

import Gym_APSIM  # noqa: F401  注册环境
from Gym_APSIM.envs.config import *
from Gym_APSIM.envs.filter_wrappers import FertilizationRestrictions
from Gym_APSIM.envs.utils import start_apsim, terminate_apsim

_DIR = os.path.dirname(os.path.abspath(__file__))
SWFAC_INDEX = None  # 观测中水分胁迫 (1 - Fw) 的位置


def state_index(key):
    """返回某个状态变量在观测向量中的位置 (sw/NO3/ocarbon 占 7 个位置)"""
    offset = 0
    for k in STATE_SPACE:
        if k == key:
            return offset
        offset += 7 if k in ('sw', 'NO3', 'ocarbon') else 1
    raise KeyError(key)


def fert_levels():
    if INC_IRRIGATION:
        return sorted({a[0] for a in ACTIONS_W_IRRIGATION})
    return sorted(set(ACTIONS_NO_IRRIGATION))


def irrig_levels():
    return sorted({a[1] for a in ACTIONS_W_IRRIGATION}) if INC_IRRIGATION else [0]


def to_action(fert, irrig):
    if INC_IRRIGATION:
        return ACTIONS_W_IRRIGATION.index((fert, irrig))
    return ACTIONS_NO_IRRIGATION.index(fert)


def run_policy(env, fert, timing, irrig_threshold, irrig_amount):
    """在整个模拟上运行一个固定方案, 返回汇总结果"""
    das_idx = STATE_DIM - len(EXTRA_FEATURES) + EXTRA_FEATURES.index('das')
    swfac_idx = state_index('swfac')
    totals = {"reward": 0.0, "cumulative_yield": 0.0, "nitrogen_input": 0.0,
              "irrigation": 0.0, "nitrogen_leaching": 0.0}
    season_yields = []
    sim_finished = False
    while not sim_finished:
        obs, info = env.reset()
        done = False
        while not done:
            das = int(obs[das_idx])
            f = fert if das in timing else 0
            # 只在作物生长期 (das > 0) 按水分胁迫灌溉
            w = irrig_amount if (irrig_threshold is not None and das > 0 and obs[swfac_idx] > irrig_threshold) else 0
            obs, r, te, tr, info = env.step(to_action(f, w))
            totals["reward"] += r
            if info["yield"]:
                season_yields.append(round(info["yield"]))
            done = te or tr
        for k in ("cumulative_yield", "nitrogen_input", "irrigation", "nitrogen_leaching"):
            totals[k] += info[k]
        sim_finished = info.get("sim_finished", False) or EPISODE_MODE != "season"
    totals["season_yields"] = " ".join(map(str, season_yields))
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--reward_func', choices=list(REWARD_WEIGHTS.keys()), required=True)
    parser.add_argument('--fert_levels', type=int, nargs='*', default=None,
                        help="每次施氮量 (kg N/ha), 默认用动作空间里所有非零档位")
    parser.add_argument('--timings', nargs='*', default=["1", "30", "1,30"],
                        help="施肥时间, 播后天数, 多次用逗号隔开 (默认: 1  30  1,30)")
    parser.add_argument('--irrig_thresholds', nargs='*', default=["none", "0.3"],
                        help="水分胁迫 (1-Fw) 超过该值时灌溉; none 表示不灌溉 (默认: none 0.3)")
    parser.add_argument('--irrig_amount', type=int, default=None,
                        help="每次灌溉量 (mm), 默认用动作空间里最大的灌溉档位")
    args = parser.parse_args()

    levels = args.fert_levels or [f for f in fert_levels() if f > 0]
    timings = [tuple(int(x) for x in t.split(',')) for t in args.timings]
    thresholds = [None if t == "none" else float(t) for t in args.irrig_thresholds]
    if not INC_IRRIGATION:
        thresholds = [None]
    irrig_amount = args.irrig_amount or max(irrig_levels())

    # 不施肥的方案只需要跑一次
    policies = [(0, (), th) for th in thresholds]
    policies += [(f, t, th) for f, t, th in itertools.product(levels, timings, thresholds)]
    if any(len(t) > MAX_FERTILIZATIONS for t in timings):
        print(f"注意: 超过 MAX_FERTILIZATIONS={MAX_FERTILIZATIONS} 的施肥会被 FertilizationRestrictions 拦下")

    apsim = start_apsim(APSIM_DIR)
    env = gym.make("GymAPSIM-v0/Gym_APSIM-v0", render_mode=None,
                   func_weights=REWARD_WEIGHTS[args.reward_func], APSIM_Socket=apsim['apsim_socket'])
    env = FertilizationRestrictions(env)

    out_dir = os.path.join(_DIR, "..", "logging", "baselines")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"baselines_{args.reward_func}.csv")

    rows = []
    try:
        for i, (fert, timing, th) in enumerate(policies, 1):
            res = run_policy(env, fert, timing, th, irrig_amount)
            row = {"fert_per_application": fert,
                   "timing_das": ",".join(map(str, timing)) or "-",
                   "irrigation_rule": "none" if th is None else f"{irrig_amount}mm if water stress>{th}",
                   **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items()}}
            rows.append(row)
            print(f"[{i}/{len(policies)}] {row}")
    finally:
        terminate_apsim(apsim)
        if rows:
            rows.sort(key=lambda r: r["reward"], reverse=True)
            with open(out_path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print(f"\n结果已写入 {out_path}")
            print("最优方案:", rows[0])


if __name__ == '__main__':
    main()
