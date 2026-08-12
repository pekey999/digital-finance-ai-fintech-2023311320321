# -*- coding: utf-8 -*-

"""
加分实验1：基于强化学习的个性化岗位推荐排序
================================================

方法：
    Linear Contextual Bandit / LinUCB

实验目的：
    比较三种岗位推荐策略：
    1. Random：随机推荐
    2. Static：固定权重规则推荐
    3. LinUCB：根据用户反馈动态学习偏好的强化学习推荐

输入：
    岗位推荐特征表.xlsx

输出：
    强化学习岗位推荐结果.xlsx
    图A1_累计Reward对比.png
    图A2_LinUCB最终Top10岗位.png

说明：
    本实验属于离线模拟实验。
    用户真实偏好由隐藏权重模拟，LinUCB事先不知道这些权重，
    只能通过多轮推荐反馈逐渐学习。
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager


# ============================================================
# 1. 路径与基本参数
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "outputs" / "part5_bonus"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
INPUT_FILE = OUTPUT_DIR / "岗位推荐特征表.xlsx"
OUTPUT_FILE = OUTPUT_DIR / "强化学习岗位推荐结果.xlsx"
FIG1_FILE = OUTPUT_DIR / "图A1_累计Reward对比.png"
FIG2_FILE = OUTPUT_DIR / "图A2_LinUCB最终Top10岗位.png"


# 固定随机种子，保证实验可复现
SEED = 20260808

# 模拟推荐交互次数
N_ROUNDS = 500

# LinUCB探索强度
ALPHA = 0.80

# 模拟用户反馈噪声
NOISE_STD = 0.05


# ============================================================
# 2. 中文字体
# ============================================================

FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans CN",
    "Arial Unicode MS",
]

available_fonts = {
    f.name for f in font_manager.fontManager.ttflist
}

for font in FONT_CANDIDATES:
    if font in available_fonts:
        plt.rcParams["font.sans-serif"] = [font]
        break

plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# 3. 六维岗位特征
# ============================================================

FEATURES = [
    "技能匹配度",
    "AI技能匹配度",
    "金融业务匹配度",
    "学历适配度",
    "应届适配度",
    "职业安全度",
]


# ============================================================
# 4. 模拟学生的“真实隐藏偏好”
# ============================================================

"""
注意：
这组权重只用于构造模拟用户真实反馈。

LinUCB算法并不知道这些权重。

学生画像：
    金融专业本科应届生，
    希望进入金融科技相关岗位，
    重视金融业务适配、学历门槛、应届友好度，
    同时关注长期职业安全。

权重之和 = 1
"""

TRUE_PREFERENCE = np.array([
    0.10,   # 技能匹配度
    0.05,   # AI技能匹配度
    0.25,   # 金融业务匹配度
    0.25,   # 学历适配度
    0.20,   # 应届适配度
    0.15,   # 职业安全度
])


# ============================================================
# 5. 读取岗位数据
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"找不到输入文件：{INPUT_FILE}"
    )

df = pd.read_excel(INPUT_FILE)

print("=" * 70)
print("LinUCB强化学习岗位推荐实验")
print("=" * 70)

print("原始岗位数：", len(df))


# ============================================================
# 6. 硬性资格筛选
# ============================================================

"""
模拟对象：
    本科应届生

因此先排除：
    学历明显不匹配的岗位；
    对应届生明显不友好的岗位。

这是推荐系统中的候选集过滤，
不是强化学习Reward的一部分。
"""

eligible = df[
    (df["学历适配度"] >= 0.50)
    &
    (df["应届适配度"] >= 0.50)
].copy()

eligible = eligible.reset_index(drop=True)

print("通过资格筛选岗位数：", len(eligible))
print(
    "被排除岗位数：",
    len(df) - len(eligible)
)


# ============================================================
# 7. 构造 Context 向量
# ============================================================

X = eligible[FEATURES].astype(float).values

n_jobs = len(eligible)
n_features = len(FEATURES)


# ============================================================
# 8. 构造模拟用户真实Reward
# ============================================================

"""
真实基础满意度：

    r = x^T theta_true

其中：

    x          = 岗位六维特征
    theta_true = 模拟学生隐藏偏好

因为六维特征均在0—1，
且权重和为1，
所以理论Reward也处于0—1附近。
"""

true_reward = X @ TRUE_PREFERENCE

true_reward = np.clip(
    true_reward,
    0,
    1
)

eligible["模拟真实偏好得分"] = true_reward


# ============================================================
# 9. Random策略
# ============================================================

rng = np.random.default_rng(SEED)

# 为三种算法预生成同一组反馈噪声
# 使方法之间比较更加公平
common_noise = rng.normal(
    loc=0,
    scale=NOISE_STD,
    size=N_ROUNDS
)

random_rewards = []

random_choices = []

for t in range(N_ROUNDS):

    job_idx = rng.integers(
        low=0,
        high=n_jobs
    )

    reward = np.clip(
        true_reward[job_idx]
        + common_noise[t],
        0,
        1
    )

    random_rewards.append(reward)
    random_choices.append(job_idx)


# ============================================================
# 10. Static固定规则策略
# ============================================================

"""
Static策略使用上一阶段已经设定好的
“固定规则推荐得分”。

它不会根据反馈更新。
"""

static_best_idx = int(
    eligible["固定规则推荐得分"]
    .astype(float)
    .values
    .argmax()
)

static_rewards = []

static_choices = []

for t in range(N_ROUNDS):

    reward = np.clip(
        true_reward[static_best_idx]
        + common_noise[t],
        0,
        1
    )

    static_rewards.append(reward)
    static_choices.append(static_best_idx)


# ============================================================
# 11. LinUCB强化学习
# ============================================================

"""
Linear Contextual Bandit：

A用于记录岗位特征信息；
b用于记录特征与Reward之间的关系。

模型估计：

    theta_hat = A^(-1)b

每轮岗位选择依据：

    UCB =
        预测Reward
        +
        探索奖励

即：

    x^T theta_hat
        +
    alpha * sqrt(x^T A^(-1)x)
"""


# 初始化
A = np.eye(n_features)

b = np.zeros(n_features)

linucb_rewards = []

linucb_choices = []

theta_history = []


for t in range(N_ROUNDS):

    # --------------------------------------------
    # 11.1 根据历史反馈估计用户偏好
    # --------------------------------------------

    A_inv = np.linalg.inv(A)

    theta_hat = A_inv @ b


    # --------------------------------------------
    # 11.2 对所有候选岗位计算预测收益
    # --------------------------------------------

    predicted_reward = X @ theta_hat


    # --------------------------------------------
    # 11.3 计算探索奖励
    # --------------------------------------------

    uncertainty = np.sqrt(
        np.einsum(
            "ij,jk,ik->i",
            X,
            A_inv,
            X,
        )
    )


    # --------------------------------------------
    # 11.4 LinUCB推荐得分
    # --------------------------------------------

    ucb_score = (
        predicted_reward
        +
        ALPHA * uncertainty
    )


    # --------------------------------------------
    # 11.5 选择UCB最高的岗位
    # --------------------------------------------

    job_idx = int(
        np.argmax(ucb_score)
    )


    # --------------------------------------------
    # 11.6 获得模拟用户反馈
    # --------------------------------------------

    reward = np.clip(
        true_reward[job_idx]
        + common_noise[t],
        0,
        1
    )


    # --------------------------------------------
    # 11.7 更新模型
    # --------------------------------------------

    x = X[job_idx]

    A += np.outer(x, x)

    b += reward * x


    linucb_rewards.append(reward)

    linucb_choices.append(job_idx)

    theta_history.append(
        theta_hat.copy()
    )


# ============================================================
# 12. 最终学习到的用户偏好
# ============================================================

A_inv = np.linalg.inv(A)

theta_final = A_inv @ b


print("\n" + "=" * 70)
print("隐藏真实偏好 vs LinUCB学习结果")
print("=" * 70)

for i, feature in enumerate(FEATURES):

    print(
        f"{feature:<12}"
        f"真实={TRUE_PREFERENCE[i]:.3f}   "
        f"学习={theta_final[i]:.3f}"
    )


# ============================================================
# 13. 计算最终LinUCB岗位排序
# ============================================================

"""
训练结束以后不再使用UCB探索项。

最终推荐排名只使用：

    x^T theta_hat

即模型已经学习到的用户偏好。
"""

eligible["LinUCB最终推荐得分"] = (
    X @ theta_final
)

eligible["LinUCB训练选择次数"] = 0


choice_counts = pd.Series(
    linucb_choices
).value_counts()

for idx, count in choice_counts.items():

    eligible.loc[
        int(idx),
        "LinUCB训练选择次数"
    ] = int(count)


ranking = eligible.sort_values(
    "LinUCB最终推荐得分",
    ascending=False
).copy()

ranking = ranking.reset_index(drop=True)

ranking.insert(
    0,
    "LinUCB推荐排名",
    np.arange(
        1,
        len(ranking) + 1
    )
)


# ============================================================
# 14. 推荐效果指标
# ============================================================

random_rewards = np.array(
    random_rewards,
    dtype=float
)

static_rewards = np.array(
    static_rewards,
    dtype=float
)

linucb_rewards = np.array(
    linucb_rewards,
    dtype=float
)


random_cumulative = np.cumsum(
    random_rewards
)

static_cumulative = np.cumsum(
    static_rewards
)

linucb_cumulative = np.cumsum(
    linucb_rewards
)


# 理论最优岗位
oracle_best_reward = float(
    np.max(true_reward)
)

oracle_total_reward = (
    oracle_best_reward
    * N_ROUNDS
)


metrics = pd.DataFrame({
    "推荐方法": [
        "Random",
        "Static固定规则",
        "LinUCB"
    ],

    "平均Reward": [
        random_rewards.mean(),
        static_rewards.mean(),
        linucb_rewards.mean(),
    ],

    "累计Reward": [
        random_cumulative[-1],
        static_cumulative[-1],
        linucb_cumulative[-1],
    ],

    "相对Oracle累计Regret": [
        oracle_total_reward
        - random_cumulative[-1],

        oracle_total_reward
        - static_cumulative[-1],

        oracle_total_reward
        - linucb_cumulative[-1],
    ],
})


print("\n" + "=" * 70)
print("三种推荐方法对比")
print("=" * 70)

print(
    metrics.to_string(
        index=False
    )
)


# ============================================================
# 15. 输出最终Top10
# ============================================================

top10_columns = [
    "LinUCB推荐排名",
    "公司名称",
    "岗位名称",
    "岗位类别",
    "薪资",
    "LinUCB最终推荐得分",
    "固定规则推荐得分",
    "模拟真实偏好得分",
    "技能匹配度",
    "AI技能匹配度",
    "金融业务匹配度",
    "学历适配度",
    "应届适配度",
    "职业安全度",
    "最终风险指数",
    "风险等级",
]


top10 = ranking[
    top10_columns
].head(10).copy()


print("\n" + "=" * 70)
print("LinUCB最终推荐Top 10")
print("=" * 70)

print(
    top10[
        [
            "LinUCB推荐排名",
            "公司名称",
            "岗位名称",
            "LinUCB最终推荐得分",
            "最终风险指数",
        ]
    ].to_string(index=False)
)


# ============================================================
# 16. 学习参数表
# ============================================================

parameter_table = pd.DataFrame({
    "推荐维度": FEATURES,
    "模拟真实偏好权重": TRUE_PREFERENCE,
    "LinUCB最终学习权重": theta_final,
})

parameter_table[
    "绝对误差"
] = np.abs(
    parameter_table["模拟真实偏好权重"]
    -
    parameter_table["LinUCB最终学习权重"]
)


# ============================================================
# 17. 交互历史
# ============================================================

history = pd.DataFrame({
    "轮次": np.arange(
        1,
        N_ROUNDS + 1
    ),

    "Random单期Reward":
        random_rewards,

    "Static单期Reward":
        static_rewards,

    "LinUCB单期Reward":
        linucb_rewards,

    "Random累计Reward":
        random_cumulative,

    "Static累计Reward":
        static_cumulative,

    "LinUCB累计Reward":
        linucb_cumulative,
})


# ============================================================
# 18. 保存Excel
# ============================================================

with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="xlsxwriter"
) as writer:

    top10.to_excel(
        writer,
        sheet_name="Top10推荐",
        index=False
    )

    ranking.to_excel(
        writer,
        sheet_name="全部岗位LinUCB排名",
        index=False
    )

    metrics.to_excel(
        writer,
        sheet_name="模型效果比较",
        index=False
    )

    parameter_table.to_excel(
        writer,
        sheet_name="偏好学习结果",
        index=False
    )

    history.to_excel(
        writer,
        sheet_name="500轮交互记录",
        index=False
    )


# ============================================================
# 19. 图A1：累计Reward曲线
# ============================================================

fig, ax = plt.subplots(
    figsize=(9.5, 5.5)
)

rounds = np.arange(
    1,
    N_ROUNDS + 1
)

ax.plot(
    rounds,
    random_cumulative,
    label="Random",
    linewidth=1.5,
)

ax.plot(
    rounds,
    static_cumulative,
    label="Static固定规则",
    linewidth=1.8,
)

ax.plot(
    rounds,
    linucb_cumulative,
    label="LinUCB",
    linewidth=2.0,
)

ax.set_title(
    "不同岗位推荐策略的累计Reward比较",
    fontsize=15,
    pad=14,
)

ax.set_xlabel(
    "模拟推荐交互轮次"
)

ax.set_ylabel(
    "累计Reward"
)

ax.legend(
    frameon=False
)

ax.grid(
    axis="y",
    alpha=0.25
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

fig.savefig(
    FIG1_FILE,
    dpi=400,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)


# ============================================================
# 20. 图A2：最终Top10岗位
# ============================================================

plot_df = top10.copy()

plot_df = plot_df.sort_values(
    "LinUCB最终推荐得分",
    ascending=True
)

labels = (
    plot_df["公司名称"].astype(str)
    + "｜"
    + plot_df["岗位名称"].astype(str)
)

fig, ax = plt.subplots(
    figsize=(10, 6.5)
)

ax.barh(
    labels,
    plot_df["LinUCB最终推荐得分"]
)

ax.set_title(
    "LinUCB最终Top10岗位推荐结果",
    fontsize=15,
    pad=14,
)

ax.set_xlabel(
    "LinUCB最终推荐得分"
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.grid(
    axis="x",
    alpha=0.20
)

for i, value in enumerate(
    plot_df["LinUCB最终推荐得分"]
):

    ax.text(
        value + 0.005,
        i,
        f"{value:.3f}",
        va="center",
        fontsize=8.5,
    )

fig.tight_layout()

fig.savefig(
    FIG2_FILE,
    dpi=400,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)


# ============================================================
# 21. 完成
# ============================================================

print("\n" + "=" * 70)

print(
    "实验完成。"
)

print(
    f"结果Excel：{OUTPUT_FILE}"
)

print(
    f"图A1：{FIG1_FILE}"
)

print(
    f"图A2：{FIG2_FILE}"
)

print("=" * 70)