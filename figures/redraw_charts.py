# -*- coding: utf-8 -*-
"""基于实验二真实结果重绘 6 张图表。所有数字来自 README.md 与课程实验报告。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import os

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.dirname(os.path.abspath(__file__))
DPI = 160
TEAL = "#157468"
BLUE = "#2E6F8E"
CORAL = "#E07A5F"
AMBER = "#E9B44C"
GREEN = "#3A9D7E"
GRAY = "#8A9AA5"

def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)

# ---- 图1 特征重要性 Top5（真实分裂次数来自 README） ----
names = ["行为总次数", "浏览量", "浏览转加购率", "加购转购买率", "活跃天数"]
vals = [1428, 1244, 1106, 815, 652]
fig, ax = plt.subplots(figsize=(9, 5.5))
colors = [TEAL, BLUE, GREEN, AMBER, GRAY]
bars = ax.barh(names[::-1], vals[::-1], color=colors[::-1], height=0.62)
for b, v in zip(bars, vals[::-1]):
    ax.text(v + 18, b.get_y() + b.get_height()/2, str(v), va="center", fontsize=11, color="#333")
ax.set_xlabel("特征重要性得分（LightGBM 分裂次数）", fontsize=11)
ax.set_title("图 1  LightGBM 核心特征重要性 Top 5", fontsize=14, fontweight="bold", pad=12)
ax.set_xlim(0, max(vals) * 1.16)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=11)
fig.subplots_adjust(bottom=0.19)
fig.text(0.5, 0.03, "高频浏览却未转化，是用户流失的重要征兆", ha="center", fontsize=10, color="#666")
save(fig, "fig1_feature_importance.png")

# ---- 图2 四模型 AUC 对比（README 四模型性能表） ----
models = ["Logistic\nRegression", "Random\nForest", "XGBoost", "LightGBM"]
auc = [0.7061, 0.7397, 0.7418, 0.6977]
fig, ax = plt.subplots(figsize=(9, 5.5))
cols = [GRAY, BLUE, CORAL, GRAY]
bars = ax.bar(models, auc, color=cols, width=0.55)
for b, v in zip(bars, auc):
    ax.text(b.get_x()+b.get_width()/2, v+0.006, f"{v:.4f}", ha="center", fontsize=11, fontweight="bold", color="#333")
ax.set_ylim(0.65, 0.79)
ax.set_ylabel("AUC", fontsize=11)
ax.set_title("图 2  四模型 AUC 对比（测试集）", fontsize=14, fontweight="bold", pad=12)
ax.axhline(0.7, ls="--", lw=0.8, color="#999")
ax.text(3.45, 0.701, "0.7 基准", fontsize=9, color="#888", va="bottom")
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=11)
fig.text(0.5, 0.008, "XGBoost 最优 AUC = 0.7418", ha="center", fontsize=10, color="#666")
save(fig, "fig2_model_auc_compare.png")

# ---- 图3 四模型 F1 对比（README 四模型性能表） ----
f1 = [0.1213, 0.1488, 0.1585, 0.1270]
fig, ax = plt.subplots(figsize=(9, 5.5))
bars = ax.bar(models, f1, color=cols, width=0.55)
for b, v in zip(bars, f1):
    ax.text(b.get_x()+b.get_width()/2, v+0.003, f"{v:.4f}", ha="center", fontsize=11, fontweight="bold", color="#333")
ax.set_ylim(0, 0.19)
ax.set_ylabel("F1（最优阈值）", fontsize=11)
ax.set_title("图 3  四模型 F1 对比（最优阈值）", fontsize=14, fontweight="bold", pad=12)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=11)
fig.text(0.5, 0.008, "XGBoost F1 = 0.1585（阈值 0.64）", ha="center", fontsize=10, color="#666")
save(fig, "fig3_model_f1_compare.png")

# ---- 图4 风险分层占比饼图（README 风险分层表） ----
labels = ["高风险流失\nP≥0.7", "中风险摇摆\n0.4≤P<0.7", "低风险留存\nP<0.4"]
sizes = [2.42, 35.82, 61.76]
cnt = ["247 人", "3,654 人", "6,300 人"]
pcolors = ["#E07A5F", "#E9B44C", "#3A9D7E"]
fig, ax = plt.subplots(figsize=(8, 6.5))
wedges, texts, autotexts = ax.pie(
    sizes, labels=labels, colors=pcolors, startangle=90, counterclock=False,
    explode=(0.06, 0, 0), autopct="%1.2f%%", pctdistance=0.72,
    wedgeprops=dict(edgecolor="white", linewidth=2),
    textprops=dict(fontsize=11))
for t in autotexts:
    t.set_fontweight("bold")
    t.set_color("white")
ax.set_title("图 4  全量用户流失风险分层占比", fontsize=14, fontweight="bold", pad=14)
ax.legend(wedges, [f"{l.replace(chr(10),' ')}  {c}" for l, c in zip(labels, cnt)],
          loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False, fontsize=10)
save(fig, "fig4_risk_segmentation.png")

# ---- 图5 流失标签分布（README：流失占比 2.85%，233:7927） ----
fig, ax = plt.subplots(figsize=(8, 4.6))
parts = [97.15, 2.85]
ax.barh([""], [parts[0]], color="#3A9D7E", height=0.5, label="未流失 7,927（97.15%）")
ax.barh([""], [parts[1]], left=[parts[0]], color="#E07A5F", height=0.5, label="流失 233（2.85%）")
ax.text(parts[0]/2, 0, "97.15%", ha="center", va="center", color="white", fontsize=12, fontweight="bold")
ax.text(parts[0]+parts[1]/2, 0, "2.85%", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
ax.set_xlim(0, 100)
ax.set_yticks([])
ax.set_xlabel("用户占比（%）", fontsize=11)
ax.set_title("图 5  流失标签分布（类别高度不平衡）", fontsize=14, fontweight="bold", pad=12)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=10)
ax.spines[["top", "right", "left"]].set_visible(False)
save(fig, "fig5_churn_distribution.png")

# ---- 图6 分层抽样分布（README：高230/中2763/低7209） ----
seg = ["高活跃\n(≥10次购买)", "中活跃\n(3-9次)", "低活跃\n(0-2次)"]
nums = [230, 2763, 7209]
fig, ax = plt.subplots(figsize=(9, 5.5))
bars = ax.bar(seg, nums, color=[TEAL, BLUE, GRAY], width=0.55)
for b, v in zip(bars, nums):
    ax.text(b.get_x()+b.get_width()/2, v+120, f"{v:,}", ha="center", fontsize=11, fontweight="bold", color="#333")
ax.set_ylim(0, 8500)
ax.set_ylabel("用户数", fontsize=11)
ax.set_title("图 6  分层抽样结果（共 10,202 名用户）", fontsize=14, fontweight="bold", pad=12)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=11)
fig.text(0.5, 0.008, "按购买频次 1:2:1 分层抽样（随机种子 2026）", ha="center", fontsize=10, color="#666")
save(fig, "fig6_sampling_distribution.png")

print("\n=== 6 张图全部生成完成 ===")
