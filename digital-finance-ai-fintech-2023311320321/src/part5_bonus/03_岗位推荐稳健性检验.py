# -*- coding: utf-8 -*-

"""
加分实验1：20随机种子稳健性检验 + 图A2标签优化
================================================

输入：
    岗位推荐特征表.xlsx

输出：
    稳健性检验结果.xlsx
    图A2_LinUCB最终Top10岗位_优化版.png
    图A3_20随机种子稳健性检验.png

说明：
    1. 使用20个随机种子重复500轮Random / Static / LinUCB实验；
    2. 比较平均累计Reward、标准差、Regret以及LinUCB相对Static的胜率；
    3. 使用主随机种子20260808重新生成LinUCB最终Top10；
    4. 缩短过长公司名称，优化Top10图表可读性。
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager


# ============================================================
# 1. 路径与参数
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "outputs" / "part5_bonus"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
INPUT_FILE = OUTPUT_DIR / "岗位推荐特征表.xlsx"
OUTPUT_FILE = OUTPUT_DIR / "稳健性检验结果.xlsx"
FIG2_FILE = OUTPUT_DIR / "图A2_LinUCB最终Top10岗位_优化版.png"
FIG3_FILE = OUTPUT_DIR / "图A3_20随机种子稳健性检验.png"

N_ROUNDS = 500
ALPHA = 0.80
NOISE_STD = 0.05

# 主结果使用原实验随机种子
MAIN_SEED = 20260808

# 稳健性检验：20个随机种子
SEEDS = list(range(20260801, 20260821))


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
# 3. 六维岗位特征与模拟真实偏好
# ============================================================

FEATURES = [
    "技能匹配度",
    "AI技能匹配度",
    "金融业务匹配度",
    "学历适配度",
    "应届适配度",
    "职业安全度",
]

TRUE_PREFERENCE = np.array([
    0.10,
    0.05,
    0.25,
    0.25,
    0.20,
    0.15,
])


# ============================================================
# 4. 读取并筛选候选岗位
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"找不到输入文件：{INPUT_FILE}")

df = pd.read_excel(INPUT_FILE)

eligible = df[
    (df["学历适配度"] >= 0.50)
    & (df["应届适配度"] >= 0.50)
].copy().reset_index(drop=True)

X = eligible[FEATURES].astype(float).values

n_jobs = len(eligible)
n_features = len(FEATURES)

true_reward = np.clip(
    X @ TRUE_PREFERENCE,
    0,
    1
)

eligible["模拟真实偏好得分"] = true_reward

static_best_idx = int(
    eligible["固定规则推荐得分"]
    .astype(float)
    .values
    .argmax()
)

oracle_best_reward = float(np.max(true_reward))
oracle_total_reward = oracle_best_reward * N_ROUNDS


# ============================================================
# 5. 单个随机种子的完整实验
# ============================================================

def run_one_seed(seed: int):
    """
    返回：
        seed级汇总指标
        最终LinUCB学习权重
        LinUCB选择历史
    """

    rng = np.random.default_rng(seed)

    # 三种方法共享同一条反馈噪声序列，便于公平比较
    common_noise = rng.normal(
        loc=0,
        scale=NOISE_STD,
        size=N_ROUNDS
    )

    # ------------------------
    # Random
    # ------------------------
    random_rewards = []

    for t in range(N_ROUNDS):
        job_idx = rng.integers(0, n_jobs)

        reward = np.clip(
            true_reward[job_idx] + common_noise[t],
            0,
            1
        )

        random_rewards.append(reward)

    # ------------------------
    # Static
    # ------------------------
    static_rewards = []

    for t in range(N_ROUNDS):
        reward = np.clip(
            true_reward[static_best_idx] + common_noise[t],
            0,
            1
        )

        static_rewards.append(reward)

    # ------------------------
    # LinUCB
    # ------------------------
    A = np.eye(n_features)
    b = np.zeros(n_features)

    linucb_rewards = []
    linucb_choices = []

    for t in range(N_ROUNDS):
        A_inv = np.linalg.inv(A)
        theta_hat = A_inv @ b

        predicted_reward = X @ theta_hat

        uncertainty = np.sqrt(
            np.einsum(
                "ij,jk,ik->i",
                X,
                A_inv,
                X,
            )
        )

        ucb_score = (
            predicted_reward
            + ALPHA * uncertainty
        )

        job_idx = int(np.argmax(ucb_score))

        reward = np.clip(
            true_reward[job_idx] + common_noise[t],
            0,
            1
        )

        x = X[job_idx]

        A += np.outer(x, x)
        b += reward * x

        linucb_rewards.append(reward)
        linucb_choices.append(job_idx)

    # 最终参数
    theta_final = np.linalg.inv(A) @ b

    random_rewards = np.array(random_rewards, dtype=float)
    static_rewards = np.array(static_rewards, dtype=float)
    linucb_rewards = np.array(linucb_rewards, dtype=float)

    random_total = float(random_rewards.sum())
    static_total = float(static_rewards.sum())
    linucb_total = float(linucb_rewards.sum())

    result = {
        "随机种子": seed,

        "Random平均Reward": random_rewards.mean(),
        "Static平均Reward": static_rewards.mean(),
        "LinUCB平均Reward": linucb_rewards.mean(),

        "Random累计Reward": random_total,
        "Static累计Reward": static_total,
        "LinUCB累计Reward": linucb_total,

        "Random_Regret": oracle_total_reward - random_total,
        "Static_Regret": oracle_total_reward - static_total,
        "LinUCB_Regret": oracle_total_reward - linucb_total,

        "LinUCB是否优于Static": int(linucb_total > static_total),
    }

    return result, theta_final, linucb_choices


# ============================================================
# 6. 20随机种子重复实验
# ============================================================

records = []
theta_records = []

main_theta = None
main_choices = None

for seed in SEEDS:

    result, theta_final, choices = run_one_seed(seed)

    records.append(result)

    theta_row = {
        "随机种子": seed,
    }

    for i, feature in enumerate(FEATURES):
        theta_row[f"{feature}_学习权重"] = theta_final[i]

    theta_records.append(theta_row)

    if seed == MAIN_SEED:
        main_theta = theta_final
        main_choices = choices


seed_results = pd.DataFrame(records)
theta_results = pd.DataFrame(theta_records)


# ============================================================
# 7. 汇总均值、标准差与胜率
# ============================================================

summary = pd.DataFrame({
    "推荐方法": [
        "Random",
        "Static固定规则",
        "LinUCB"
    ],

    "平均累计Reward": [
        seed_results["Random累计Reward"].mean(),
        seed_results["Static累计Reward"].mean(),
        seed_results["LinUCB累计Reward"].mean(),
    ],

    "累计Reward标准差": [
        seed_results["Random累计Reward"].std(ddof=1),
        seed_results["Static累计Reward"].std(ddof=1),
        seed_results["LinUCB累计Reward"].std(ddof=1),
    ],

    "平均Regret": [
        seed_results["Random_Regret"].mean(),
        seed_results["Static_Regret"].mean(),
        seed_results["LinUCB_Regret"].mean(),
    ],

    "Regret标准差": [
        seed_results["Random_Regret"].std(ddof=1),
        seed_results["Static_Regret"].std(ddof=1),
        seed_results["LinUCB_Regret"].std(ddof=1),
    ],
})

linucb_win_rate = (
    seed_results["LinUCB是否优于Static"].mean()
)

comparison_summary = pd.DataFrame({
    "指标": [
        "随机种子数量",
        "每个种子交互轮次",
        "LinUCB优于Static次数",
        "LinUCB优于Static比例",
        "LinUCB相对Static平均累计Reward差",
        "LinUCB相对Static平均Regret下降",
    ],

    "结果": [
        len(SEEDS),
        N_ROUNDS,
        int(seed_results["LinUCB是否优于Static"].sum()),
        linucb_win_rate,
        (
            seed_results["LinUCB累计Reward"]
            - seed_results["Static累计Reward"]
        ).mean(),
        (
            seed_results["Static_Regret"]
            - seed_results["LinUCB_Regret"]
        ).mean(),
    ],
})


# ============================================================
# 8. 主随机种子的最终Top10
# ============================================================

if main_theta is None:
    _, main_theta, main_choices = run_one_seed(MAIN_SEED)

eligible["LinUCB最终推荐得分"] = (
    X @ main_theta
)

ranking = eligible.sort_values(
    "LinUCB最终推荐得分",
    ascending=False
).copy().reset_index(drop=True)

ranking.insert(
    0,
    "LinUCB推荐排名",
    np.arange(1, len(ranking) + 1)
)

top10 = ranking.head(10).copy()


# ============================================================
# 9. 优化公司名称标签
# ============================================================

def short_company(value):
    """
    缩短过长公司名称。
    例如：
    金一文化，子公司：北京开科唯识技术股份有限公司深圳分公司
    -> 金一文化
    """

    text = str(value)

    separators = [
        "，子公司：",
        "；子公司：",
        "，子公司",
        "；子公司",
        "，",
        "；",
    ]

    for sep in separators:
        if sep in text:
            text = text.split(sep)[0]
            break

    text = text.strip()

    if len(text) > 8:
        text = text[:8]

    return text


top10["图表公司简称"] = top10["公司名称"].apply(
    short_company
)

top10["图表标签"] = (
    top10["图表公司简称"]
    + "｜"
    + top10["岗位名称"].astype(str)
)


# ============================================================
# 10. 图A2：优化后的Top10岗位
# ============================================================

plot_df = top10.sort_values(
    "LinUCB最终推荐得分",
    ascending=True
).copy()

fig, ax = plt.subplots(
    figsize=(10.8, 6.6)
)

ax.barh(
    plot_df["图表标签"],
    plot_df["LinUCB最终推荐得分"]
)

ax.set_title(
    "LinUCB最终Top10岗位推荐结果",
    fontsize=15,
    pad=14
)

ax.set_xlabel(
    "LinUCB最终推荐得分"
)

ax.set_xlim(
    max(0, plot_df["LinUCB最终推荐得分"].min() - 0.08),
    plot_df["LinUCB最终推荐得分"].max() + 0.04
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.grid(
    axis="x",
    alpha=0.20
)

for i, row in enumerate(plot_df.itertuples()):
    ax.text(
        row.LinUCB最终推荐得分 + 0.003,
        i,
        f"{row.LinUCB最终推荐得分:.3f}",
        va="center",
        fontsize=8.5
    )

fig.tight_layout()

fig.savefig(
    FIG2_FILE,
    dpi=400,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# ============================================================
# 11. 图A3：20随机种子稳健性检验
# ============================================================

fig, ax = plt.subplots(
    figsize=(8.5, 5.6)
)

x = np.arange(len(summary))

means = summary["平均累计Reward"].values
stds = summary["累计Reward标准差"].values

ax.bar(
    x,
    means,
    yerr=stds,
    capsize=6,
    alpha=0.9
)

ax.set_xticks(x)
ax.set_xticklabels(
    summary["推荐方法"]
)

ax.set_ylabel(
    "500轮平均累计Reward"
)

ax.set_title(
    "20个随机种子下不同推荐策略的稳健性比较",
    fontsize=15,
    pad=14
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.grid(
    axis="y",
    alpha=0.20
)

for i, value in enumerate(means):
    ax.text(
        i,
        value + stds[i] + 1.5,
        f"{value:.2f}",
        ha="center",
        va="bottom",
        fontsize=9
    )

fig.tight_layout()

fig.savefig(
    FIG3_FILE,
    dpi=400,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# ============================================================
# 12. 保存Excel
# ============================================================

with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="xlsxwriter"
) as writer:

    seed_results.to_excel(
        writer,
        sheet_name="20随机种子结果",
        index=False
    )

    summary.to_excel(
        writer,
        sheet_name="稳健性汇总",
        index=False
    )

    comparison_summary.to_excel(
        writer,
        sheet_name="LinUCB对比结论",
        index=False
    )

    theta_results.to_excel(
        writer,
        sheet_name="各随机种子学习权重",
        index=False
    )

    top10.to_excel(
        writer,
        sheet_name="主实验Top10",
        index=False
    )


# ============================================================
# 13. 控制台输出
# ============================================================

print("=" * 72)
print("20随机种子稳健性检验完成")
print("=" * 72)

print("\n稳健性汇总：")
print(
    summary.to_string(
        index=False
    )
)

print("\nLinUCB vs Static：")

win_count = int(
    seed_results[
        "LinUCB是否优于Static"
    ].sum()
)

print(
    f"LinUCB优于Static："
    f"{win_count}/{len(SEEDS)} 次"
)

print(
    f"胜率："
    f"{linucb_win_rate:.1%}"
)

reward_gain = (
    seed_results["LinUCB累计Reward"]
    - seed_results["Static累计Reward"]
).mean()

regret_reduction = (
    seed_results["Static_Regret"]
    - seed_results["LinUCB_Regret"]
).mean()

print(
    f"平均累计Reward增量："
    f"{reward_gain:.3f}"
)

print(
    f"平均Regret下降："
    f"{regret_reduction:.3f}"
)

print("\n主随机种子Top10：")

print(
    top10[
        [
            "LinUCB推荐排名",
            "图表公司简称",
            "岗位名称",
            "LinUCB最终推荐得分",
            "最终风险指数",
        ]
    ].to_string(index=False)
)

print("\n输出文件：")
print(OUTPUT_FILE)
print(FIG2_FILE)
print(FIG3_FILE)
