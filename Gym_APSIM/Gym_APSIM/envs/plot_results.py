"""
画训练和评估结果图 (PNG):
  1_training_curve.png   每回合奖励 + 10 回合滑动平均 (可叠加基线)
  2_daily_evaluation.png 评估时的逐日过程: 籽粒重、叶面积指数、降雨/灌溉、施氮

用法:
  python plot_results.py --monitor ../logging/tb_logs/monitor_with_N_leaching_simulation_seed123.monitor.csv
  python plot_results.py --monitor <monitor.csv> --baselines ../logging/baselines/baselines_with_N_leaching.csv
评估图读取 model_evaluation.py 写出的 logging/eval_logs/statedata.json 和 actiondata.json。
"""
import argparse
import datetime as dt
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from Gym_APSIM.envs.config import APSIM_FILE, EPISODE_MODE

_DIR = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA, YELLOW, GREEN, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#008a17", "#9c9c9c"


def setup_style():
    # 有中文字体时用中文字体, 否则用默认字体 (标签是英文, 不受影响)
    for name in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Microsoft YaHei", "SimHei"):
        if any(name == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GRAY, "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.8, "axes.axisbelow": True})


def simulation_start_date(apsimx_path):
    """从 .apsimx 中第一个启用的模拟读取 Clock 开始日期 (statedata 中的 Day 是距开始日期的天数)"""
    with open(apsimx_path) as fh:
        root = json.load(fh)

    def walk(node, enabled=True):
        enabled = enabled and node.get("Enabled", True)
        if enabled and node.get("$type", "").startswith("Models.Clock"):
            return node.get("Start")
        for child in node.get("Children", []):
            found = walk(child, enabled)
            if found:
                return found
        return None

    start = walk(root)
    return dt.date.fromisoformat(start[:10]) if start else dt.date(2000, 1, 1)


def plot_training(monitor_csv, baselines_csv, out_path):
    m = pd.read_csv(monitor_csv, skiprows=1)
    ep = np.arange(1, len(m) + 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(ep, m.r, s=14, color=BLUE, alpha=0.35, label="Episode")
    ax.plot(ep, m.r.rolling(10, min_periods=1).mean(), color=BLUE, lw=2.2, label="10-episode moving average")
    if baselines_csv and EPISODE_MODE == "simulation":
        b = pd.read_csv(baselines_csv)
        best = b.iloc[0]
        ax.axhline(best.reward, color=ORANGE, lw=1.6, ls="--")
        ax.text(1, best.reward, f" best fixed policy {best.reward:.0f}", color="#333", va="bottom")
        zero = b[b.fert_per_application == 0].reward.max()
        ax.axhline(zero, color=GRAY, lw=1.4, ls=":")
        ax.text(1, zero, f" no fertilizer {zero:.0f}", color="#333", va="bottom")
    ax.set_xlabel(f"Episode ({EPISODE_MODE} mode)")
    ax.set_ylabel("Episode reward")
    ax.set_title("Training curve", loc="left", fontsize=13)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_daily(state_json, action_json, start, out_path):
    s = json.load(open(state_json))
    a = json.load(open(action_json))
    dates = [start + dt.timedelta(days=int(x["Day"])) for x in s]
    fert = [x["fertilizer_input"] for x in a]
    irr = [x.get("water_irrigation", 0) for x in a]

    fig, axs = plt.subplots(4, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [1.3, 1, 1, 1]})
    axs[0].plot(dates, [x["Grain Weight"] for x in s], color=GREEN, lw=1.6)
    axs[0].set_ylabel("Grain weight\n(kg/ha)")
    axs[0].set_title("Evaluation, day by day", loc="left", fontsize=13)
    axs[1].plot(dates, [x["Leaf Area Index"] for x in s], color=AQUA, lw=1.4)
    axs[1].set_ylabel("LAI\n(m²/m²)")
    axs[2].bar(dates, [x["Rain"] for x in s], color=BLUE, width=1.0, alpha=0.8, label="Rain")
    axs[2].bar(dates, [-x for x in irr], color=ORANGE, width=1.0, label="Irrigation (drawn downward)")
    axs[2].axhline(0, color=GRAY, lw=0.8)
    axs[2].set_ylabel("Rain / irrigation\n(mm/day)")
    axs[2].legend(frameon=False, loc="upper right", ncol=2, fontsize=9)
    fd = [d for d, f in zip(dates, fert) if f > 0]
    fv = [f for f in fert if f > 0]
    axs[3].vlines(fd, 0, fv, color=YELLOW, lw=2.2)
    axs[3].scatter(fd, fv, color=YELLOW, s=36, zorder=3)
    # 相隔 20 天以内的施肥合并成一个标签, 避免文字重叠
    groups = []
    for d, f in zip(fd, fv):
        if groups and (d - groups[-1][-1][0]).days <= 20:
            groups[-1].append((d, f))
        else:
            groups.append([(d, f)])
    for g in groups:
        label = " + ".join(str(f) for _, f in g) + f" (from {g[0][0].strftime('%m-%d')})"
        axs[3].annotate(label, (g[0][0], max(f for _, f in g)), textcoords="offset points", xytext=(3, 4), fontsize=8, color="#333")
    axs[3].set_ylim(0, max(fv + [1]) * 1.25)
    axs[3].set_ylabel("N applied\n(kg N/ha)")
    fig.align_ylabels(axs)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    eval_dir = os.path.join(_DIR, "..", "logging", "eval_logs")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--monitor", help="训练时 Monitor 写出的 .monitor.csv")
    parser.add_argument("--baselines", help="baseline_search.py 写出的 CSV (可选)")
    parser.add_argument("--state", default=os.path.join(eval_dir, "statedata.json"))
    parser.add_argument("--action", default=os.path.join(eval_dir, "actiondata.json"))
    parser.add_argument("--out_dir", default=os.path.join(_DIR, "..", "logging", "figures"))
    args = parser.parse_args()

    setup_style()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.monitor:
        plot_training(args.monitor, args.baselines, os.path.join(args.out_dir, "1_training_curve.png"))
    if os.path.exists(args.state) and os.path.exists(args.action):
        plot_daily(args.state, args.action, simulation_start_date(APSIM_FILE), os.path.join(args.out_dir, "2_daily_evaluation.png"))
    print("图已保存到", os.path.abspath(args.out_dir))


if __name__ == "__main__":
    main()
