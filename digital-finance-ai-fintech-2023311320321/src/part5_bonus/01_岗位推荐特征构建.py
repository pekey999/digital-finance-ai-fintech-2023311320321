# -*- coding: utf-8 -*-

"""
加分实验1：基于强化学习的个性化岗位推荐排序
步骤2：构造学生画像与岗位推荐特征

输入：
    AI替代风险评估结果.xlsx

输出：
    岗位推荐特征表.xlsx

说明：
    本步骤暂不执行强化学习，只负责将招聘文本转换为可用于
    Contextual Bandit / LinUCB 的数值化岗位特征。
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd


# ============================================================
# 1. 路径
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = REPO_ROOT / "outputs" / "part4_ai_risk" / "AI替代风险评估结果.xlsx"
OUTPUT_DIR = REPO_ROOT / "outputs" / "part5_bonus"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "岗位推荐特征表.xlsx"


# ============================================================
# 2. 模拟学生画像
# ============================================================

STUDENT_PROFILE = {
    "画像名称": "金融科技复合型本科应届生",

    # 已具备或正在学习的通用技能
    "通用技能": [
        "Python",
        "SQL",
        "Excel",
        "数据分析",
        "统计",
        "可视化",
    ],

    # AI方向基础技能
    "AI技能": [
        "机器学习",
        "深度学习",
        "大模型",
        "NLP",
        "RAG",
        "Agent",
        "Prompt",
    ],

    # 希望从事的金融科技方向
    "金融方向": [
        "金融",
        "银行",
        "风控",
        "风险",
        "支付",
        "信贷",
        "证券",
        "投资",
        "财富",
        "保险",
        "金融科技",
    ],

    "学历": "本科",
    "经验": "应届",
}


# ============================================================
# 3. 关键词词典
# ============================================================

GENERAL_SKILLS = {
    "python": ["python"],
    "sql": ["sql", "mysql", "postgresql", "oracle"],
    "excel": ["excel", "vba"],
    "数据分析": ["数据分析", "数据处理", "数据清洗", "数据挖掘"],
    "统计": ["统计", "统计学", "概率", "计量"],
    "可视化": ["可视化", "tableau", "power bi", "powerbi"],
}

AI_SKILLS = {
    "机器学习": ["机器学习", "machine learning"],
    "深度学习": ["深度学习", "deep learning"],
    "大模型": ["大模型", "llm", "语言模型"],
    "nlp": ["nlp", "自然语言处理"],
    "rag": ["rag", "检索增强"],
    "agent": ["agent", "智能体", "autogen", "langchain", "llamaindex"],
    "prompt": ["prompt", "提示词", "提示工程"],
}

FINANCE_KEYWORDS = [
    "金融",
    "银行",
    "风控",
    "风险",
    "支付",
    "信贷",
    "证券",
    "投资",
    "财富",
    "保险",
    "资管",
    "交易",
    "征信",
    "反欺诈",
    "合规",
]


# ============================================================
# 4. 基础工具函数
# ============================================================

def normalize_text(value):
    """统一文本格式。"""
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def contains_any(text, keywords):
    """文本是否包含关键词集合中的任意一个。"""
    text = normalize_text(text)
    return any(str(k).lower() in text for k in keywords)


def keyword_group_match(text, dictionary):
    """
    按技能组计算匹配率。

    例如：
        Python、SQL、Excel 三类中命中两类，
        则匹配率 = 2/3。
    """
    text = normalize_text(text)

    matched = 0

    for _, variants in dictionary.items():
        if any(v.lower() in text for v in variants):
            matched += 1

    return matched / len(dictionary) if dictionary else 0.0


# ============================================================
# 5. 学历适配度
# ============================================================

def education_fit(text):
    """
    模拟对象为本科生。

    返回：
        1.00  本科即可 / 学历不限 / 未明确要求
        0.70  本科优先或表述较模糊
        0.20  明确要求硕士及以上
        0.00  明确要求博士
    """

    text = normalize_text(text)

    if "博士" in text:
        return 0.00

    if (
        "硕士及以上" in text
        or "硕士以上" in text
        or "研究生及以上" in text
        or "硕士学历" in text
    ):
        return 0.20

    if (
        "本科及以上" in text
        or "本科以上" in text
        or "本科" in text
    ):
        return 1.00

    # 招聘文本没有明确学历条件时，
    # 不人为判定为不匹配。
    return 1.00


# ============================================================
# 6. 应届生适配度
# ============================================================

def graduate_fit(job_name, text):
    """
    判断岗位是否适合本科应届生。

    返回值不是录取概率，仅作为推荐实验中的规则型特征。
    """

    combined = normalize_text(job_name) + " " + normalize_text(text)

    # 明确应届/校招/实习岗位
    positive_words = [
        "校招",
        "校园招聘",
        "应届",
        "毕业生",
        "实习",
        "见习",
        "2025届",
        "2026届",
        "2027届",
        "25届",
        "26届",
        "27届",
    ]

    if any(word.lower() in combined for word in positive_words):
        return 1.00

    # 明确高经验要求
    high_experience_patterns = [
        r"5\s*年",
        r"五\s*年",
        r"8\s*年",
        r"八\s*年",
        r"10\s*年",
        r"十\s*年",
        r"资深",
        r"专家",
        r"负责人",
        r"总监",
    ]

    if any(re.search(pattern, combined) for pattern in high_experience_patterns):
        return 0.20

    # 中等经验要求
    medium_patterns = [
        r"3\s*年",
        r"三\s*年",
        r"2\s*年",
        r"二\s*年",
        r"两\s*年",
    ]

    if any(re.search(pattern, combined) for pattern in medium_patterns):
        return 0.50

    # 没写工作年限时不给过低惩罚
    return 0.80


# ============================================================
# 7. 金融业务匹配度
# ============================================================

def finance_fit(job_name, category, business):
    """
    根据岗位名称、岗位类别和业务内容判断金融业务相关性。
    """

    text = " ".join([
        normalize_text(job_name),
        normalize_text(category),
        normalize_text(business),
    ])

    count = sum(
        1
        for keyword in FINANCE_KEYWORDS
        if keyword.lower() in text
    )

    # 避免关键词多的岗位机械获得过高分
    if count >= 3:
        return 1.00
    elif count == 2:
        return 0.85
    elif count == 1:
        return 0.65
    else:
        return 0.30


# ============================================================
# 8. 读取数据
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"找不到输入文件：{INPUT_FILE}"
    )

df = pd.read_excel(
    INPUT_FILE,
    sheet_name="岗位风险结果"
)

print("=" * 60)
print("读取岗位风险结果")
print("=" * 60)

print("岗位数量：", len(df))


# ============================================================
# 9. 构造文本
# ============================================================

df["推荐分析文本"] = (
    df["岗位名称"].fillna("").astype(str)
    + " "
    + df["岗位类别"].fillna("").astype(str)
    + " "
    + df["业务内容概述"].fillna("").astype(str)
    + " "
    + df["能力要求"].fillna("").astype(str)
)


# ============================================================
# 10. 六维推荐特征
# ============================================================

df["技能匹配度"] = df["推荐分析文本"].apply(
    lambda x: keyword_group_match(x, GENERAL_SKILLS)
)

df["AI技能匹配度"] = df["推荐分析文本"].apply(
    lambda x: keyword_group_match(x, AI_SKILLS)
)

df["金融业务匹配度"] = df.apply(
    lambda row: finance_fit(
        row["岗位名称"],
        row["岗位类别"],
        row["业务内容概述"],
    ),
    axis=1,
)

df["学历适配度"] = df["能力要求"].apply(
    education_fit
)

df["应届适配度"] = df.apply(
    lambda row: graduate_fit(
        row["岗位名称"],
        row["能力要求"],
    ),
    axis=1,
)

# 第四部分的AI替代风险指数越高，
# 职业安全度越低。
df["职业安全度"] = (
    1 - df["最终风险指数"].astype(float) / 100
).clip(0, 1)


# ============================================================
# 11. 构造一个传统固定规则Baseline
# ============================================================

BASELINE_WEIGHTS = {
    "技能匹配度": 0.25,
    "AI技能匹配度": 0.15,
    "金融业务匹配度": 0.20,
    "学历适配度": 0.15,
    "应届适配度": 0.10,
    "职业安全度": 0.15,
}

df["固定规则推荐得分"] = 0.0

for feature, weight in BASELINE_WEIGHTS.items():
    df["固定规则推荐得分"] += (
        df[feature] * weight
    )


# ============================================================
# 12. 输出结果
# ============================================================

feature_columns = [
    "公司名称",
    "岗位名称",
    "岗位类别",
    "薪资",
    "技能匹配度",
    "AI技能匹配度",
    "金融业务匹配度",
    "学历适配度",
    "应届适配度",
    "职业安全度",
    "最终风险指数",
    "风险等级",
    "固定规则推荐得分",
]

result = df[feature_columns].copy()

result = result.sort_values(
    "固定规则推荐得分",
    ascending=False
).reset_index(drop=True)

result.insert(
    0,
    "固定规则排名",
    np.arange(1, len(result) + 1)
)

result.to_excel(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 13. 控制台检查
# ============================================================

print("\n六维特征均值：")

feature_names = [
    "技能匹配度",
    "AI技能匹配度",
    "金融业务匹配度",
    "学历适配度",
    "应届适配度",
    "职业安全度",
]

for feature in feature_names:
    print(
        f"{feature:<12} "
        f"{df[feature].mean():.3f}"
    )


print("\n" + "=" * 60)
print("固定规则推荐 Top 10")
print("=" * 60)

print(
    result[
        [
            "固定规则排名",
            "公司名称",
            "岗位名称",
            "固定规则推荐得分",
            "最终风险指数",
        ]
    ]
    .head(10)
    .to_string(index=False)
)

print(
    f"\n已保存：{OUTPUT_FILE}"
)