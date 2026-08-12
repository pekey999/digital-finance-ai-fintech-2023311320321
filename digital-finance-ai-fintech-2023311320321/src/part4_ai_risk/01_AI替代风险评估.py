# -*- coding: utf-8 -*-
"""
附件2：AI替代风险评估代码
========================

研究目的
--------
基于招聘岗位文本构建任务级 AI 替代风险指数。模型不根据岗位名称直接判断风险，
而是先由 DeepSeek 对岗位任务进行语义拆解与七维评分，再由 Python 按固定规则计算
风险指数，并通过重复评价与权重扰动检验结果稳定性。

输入文件
--------
招聘岗位汇总.xlsx，至少包含以下字段：
    公司名称、岗位名称、岗位类别、业务内容概述、能力要求

主要输出
--------
1. AI替代风险评估结果_DeepSeek.xlsx
   - 岗位风险结果
   - 三次评分明细
   - 风险分布
   - 模型说明
   - 权重敏感性
   - 数据质量问题
2. deepseek_raw_cache.jsonl：保存各轮 DeepSeek 原始评分，支持断点续跑
3. 运行日志.log：记录运行过程

方法概述
--------
1. DeepSeek：任务拆解、七维评分与文本证据提取；
2. Python：固定权重计算、三轮评分聚合、风险分级与敏感性检验；
3. 不设置基于岗位名称的保护或惩罚系数，避免将先验判断直接写入结果；
4. 风险得分用于样本内部相对比较，不解释为现实中的岗位消失概率。

运行示例
--------
完整运行：
    python "03_附件2_AI替代风险评估代码.py" --input "招聘岗位汇总.xlsx" --runs 3 --batch-size 2

小样本测试：
    python "03_附件2_AI替代风险评估代码.py" --input "招聘岗位汇总.xlsx" --limit 3 --runs 1

API Key 通过环境变量 DEEPSEEK_API_KEY 读取，不应直接写入代码。
图表与人机协同流程图由独立的“附件3_图表与人机协同流程图代码”生成。
"""

from __future__ import annotations

import argparse
import json
from json_repair import repair_json
import logging
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
from openai import OpenAI



# ============================================================
# 1. 模型参数
# ============================================================

REQUIRED_COLUMNS = [
    "公司名称",
    "岗位名称",
    "岗位类别",
    "业务内容概述",
    "能力要求",
]

# 七维指标。所有维度均由DeepSeek按0—5分评分。
DIMENSIONS = [
    "结构化程度",
    "常规重复性",
    "数据与概率处理",
    "复杂判断",
    "人际互动",
    "责任与合规",
    "创新与技能宽度",
]

# 权重之和必须等于1。
# 前三项越高，替代风险越高；后四项越高，替代风险越低。
BASE_WEIGHTS = {
    "结构化程度": 0.18,
    "常规重复性": 0.17,
    "数据与概率处理": 0.15,
    "复杂判断": 0.17,
    "人际互动": 0.10,
    "责任与合规": 0.15,
    "创新与技能宽度": 0.08,
}

RISK_BANDS = [
    (80, "极高风险"),
    (60, "高风险"),
    (40, "中风险"),
    (20, "中低风险"),
    (0, "低风险"),
]

SYSTEM_PROMPT = """
你是一名劳动经济学、金融科技与岗位任务分析研究员。
你的任务不是根据岗位名称猜测风险，而是严格依据招聘文本，对岗位内部任务进行拆解和评分。

理论口径：
1. 机器更适合大规模数据处理、模式识别、概率判断、规则明确和重复执行的任务。
2. 人类更适合有限信息下的复杂推理、目标设定、例外处理、沟通协调、伦理与合规判断、最终责任承担及创新。
3. 分析对象是“任务”，不是简单判断整个职业是否消失。
4. 不得因为岗位名称含“AI、算法、经理、运维、测试”等词而直接提高或降低分数。
5. 所有判断只能来自输入的业务内容与能力要求；信息不足时应降低data_sufficiency并说明。
6. evidence必须引用或紧贴输入文本，不得编造招聘信息中不存在的事实。
7. 输出必须是合法json，不要输出markdown或额外说明。

七个维度均为0—5分：
- 结构化程度：0=目标开放、路径不确定；5=规则、流程、输入输出高度明确。
- 常规重复性：0=高度非重复、持续变化；5=大量重复、例行、批量或标准操作。
- 数据与概率处理：0=主要依赖现场经验或非数据活动；5=以大规模数据、预测、分类、识别、监控为核心。
- 复杂判断：0=几乎不需专业判断；5=需在信息不完整、目标冲突或例外情形下作重大判断。
- 人际互动：0=基本独立执行；5=需密集沟通、谈判、说服、需求理解或跨部门协调。
- 责任与合规：0=不承担关键后果；5=涉及审批、审计、监管、法律责任、重大风险或最终裁决。
- 创新与技能宽度：0=单一窄技能；5=需跨领域知识、创造性设计、研究、架构或持续创新。

请把每一条岗位记录输出为：
{
  "row_id": 整数,
  "task_summary": ["任务1", "任务2", "任务3"],
  "scores": {
    "结构化程度": {"score": 0到5的数字, "evidence": "证据"},
    "常规重复性": {"score": 0到5的数字, "evidence": "证据"},
    "数据与概率处理": {"score": 0到5的数字, "evidence": "证据"},
    "复杂判断": {"score": 0到5的数字, "evidence": "证据"},
    "人际互动": {"score": 0到5的数字, "evidence": "证据"},
    "责任与合规": {"score": 0到5的数字, "evidence": "证据"},
    "创新与技能宽度": {"score": 0到5的数字, "evidence": "证据"}
  },
  "data_sufficiency": 0到5的数字,
  "uncertainty_note": "不确定性说明"
}

最终json格式：
{"evaluations": [上述对象, ...]}
"""


@dataclass
class Config:
    input_path: Path
    output_dir: Path
    model: str = "deepseek-v4-flash"
    runs: int = 3
    batch_size: int = 5
    max_retries: int = 6
    temperature: float = 0.1
    limit: int | None = None
    sensitivity_draws: int = 1000
    resume: bool = True


# ============================================================
# 2. 工具函数
# ============================================================

def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output_dir / "运行日志.log", encoding="utf-8"),
        ],
    )


def normalize_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def load_and_clean(path: Path, limit: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not path.exists():
        raise FileNotFoundError(f"找不到输入文件：{path}")

    df = pd.read_excel(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"输入文件缺少必要列：{missing}")

    for col in REQUIRED_COLUMNS:
        df[col] = df[col].map(normalize_text)

    # 核心字段缺失的记录不进入评分，但保留在质量检查表中。
    valid_mask = (
        df["岗位名称"].ne("")
        & df["业务内容概述"].ne("")
        & df["能力要求"].ne("")
    )
    invalid = df.loc[~valid_mask].copy()
    df = df.loc[valid_mask].copy()

    # 不以岗位名称单独去重。不同公司即使岗位名称相同，也可能对应不同任务。
    # 仅删除公司、岗位、业务内容和能力要求完全一致的重复记录。
    before = len(df)
    df = df.drop_duplicates(
        subset=["公司名称", "岗位名称", "业务内容概述", "能力要求"],
        keep="first",
    ).reset_index(drop=True)
    logging.info("删除完全重复记录：%s条", before - len(df))

    if limit is not None:
        df = df.head(limit).copy()

    df.insert(0, "row_id", np.arange(1, len(df) + 1))
    return df, invalid


def batched(items: Sequence[Dict[str, Any]], size: int) -> Iterable[List[Dict[str, Any]]]:
    for i in range(0, len(items), size):
        yield list(items[i : i + size])


def build_user_prompt(batch: List[Dict[str, Any]], run_id: int) -> str:
    compact = []
    for item in batch:
        compact.append(
            {
                "row_id": int(item["row_id"]),
                "公司名称": item["公司名称"],
                "岗位名称": item["岗位名称"],
                "岗位类别": item["岗位类别"],
                "业务内容概述": item["业务内容概述"],
                "能力要求": item["能力要求"],
            }
        )
    return (
        f"这是第{run_id}次独立评估。请逐条评估下列岗位，并仅输出json。\n"
        + json.dumps(compact, ensure_ascii=False)
    )


def safe_json_loads(text: str) -> Dict[str, Any]:
    text = (text or "").strip()

    if not text:
        raise ValueError("模型返回空内容")

    # 去除模型偶尔返回的 Markdown 代码块
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)

    # 第一层：标准 JSON 解析
    try:
        return json.loads(text)

    except json.JSONDecodeError as e:
        logging.warning(
            "标准JSON解析失败，尝试自动修复：%s",
            e
        )

        # 第二层：自动修复模型生成的不规范 JSON
        repaired = repair_json(text)

        try:
            return json.loads(repaired)

        except json.JSONDecodeError as e2:
            logging.error(
                "JSON自动修复仍失败：%s",
                e2
            )
            raise


def validate_response(payload: Dict[str, Any], expected_ids: set[int]) -> List[Dict[str, Any]]:
    evaluations = payload.get("evaluations")
    if not isinstance(evaluations, list):
        raise ValueError("响应中缺少evaluations数组")

    output: List[Dict[str, Any]] = []
    seen: set[int] = set()

    for ev in evaluations:
        row_id = int(ev.get("row_id"))
        if row_id not in expected_ids:
            raise ValueError(f"返回了未请求的row_id：{row_id}")
        if row_id in seen:
            raise ValueError(f"row_id重复：{row_id}")
        seen.add(row_id)

        scores = ev.get("scores")
        if not isinstance(scores, dict):
            raise ValueError(f"row_id={row_id}缺少scores")

        clean_scores: Dict[str, Dict[str, Any]] = {}
        for dim in DIMENSIONS:
            item = scores.get(dim)
            if not isinstance(item, dict):
                raise ValueError(f"row_id={row_id}缺少维度：{dim}")
            score = float(item.get("score"))
            if not 0 <= score <= 5:
                raise ValueError(f"row_id={row_id}维度{dim}超出0—5")
            clean_scores[dim] = {
                "score": score,
                "evidence": normalize_text(item.get("evidence", "")),
            }

        suff = float(ev.get("data_sufficiency", 0))
        suff = min(5.0, max(0.0, suff))

        output.append(
            {
                "row_id": row_id,
                "task_summary": ev.get("task_summary", []),
                "scores": clean_scores,
                "data_sufficiency": suff,
                "uncertainty_note": normalize_text(ev.get("uncertainty_note", "")),
            }
        )

    missing = expected_ids - seen
    if missing:
        raise ValueError(f"模型漏评row_id：{sorted(missing)}")
    return output


def create_client() -> OpenAI:
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "未找到DEEPSEEK_API_KEY。请先设置环境变量，不要把API Key直接写入代码。"
        )
    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")


def call_deepseek(
    client: OpenAI,
    batch: List[Dict[str, Any]],
    run_id: int,
    config: Config,
) -> List[Dict[str, Any]]:
    expected_ids = {int(x["row_id"]) for x in batch}
    user_prompt = build_user_prompt(batch, run_id)

    for attempt in range(1, config.max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=config.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                max_tokens=7000,
                temperature=config.temperature,
                stream=False,
                extra_body={
                    "thinking": {"type": "disabled"},
                    "user_id": "finance_ai_job_risk_assignment",
                },
            )

            finish_reason = response.choices[0].finish_reason
            content = response.choices[0].message.content
            if finish_reason == "length":
                raise ValueError("模型输出因max_tokens不足被截断")

            payload = safe_json_loads(content)
            return validate_response(payload, expected_ids)

        except Exception as exc:
            if attempt >= config.max_retries:
                raise RuntimeError(
                    f"DeepSeek调用连续失败{config.max_retries}次。"
                    f"run={run_id}, ids={sorted(expected_ids)}, error={exc}"
                ) from exc

            # 对429、500、503、空响应和JSON格式错误均采用指数退避。
            wait = min(60, (2 ** (attempt - 1)) + random.random())
            logging.warning(
                "API调用失败，第%s/%s次，%.1f秒后重试：%s",
                attempt,
                config.max_retries,
                wait,
                exc,
            )
            time.sleep(wait)

    raise RuntimeError("不可达代码")


# ============================================================
# 3. 风险计算与稳健性检验
# ============================================================

def calculate_risk_from_scores(
    scores: Dict[str, float],
    weights: Dict[str, float] = BASE_WEIGHTS,
) -> float:
    normalized = {k: min(5.0, max(0.0, float(v))) / 5.0 for k, v in scores.items()}

    risk = (
        weights["结构化程度"] * normalized["结构化程度"]
        + weights["常规重复性"] * normalized["常规重复性"]
        + weights["数据与概率处理"] * normalized["数据与概率处理"]
        + weights["复杂判断"] * (1 - normalized["复杂判断"])
        + weights["人际互动"] * (1 - normalized["人际互动"])
        + weights["责任与合规"] * (1 - normalized["责任与合规"])
        + weights["创新与技能宽度"] * (1 - normalized["创新与技能宽度"])
    )
    return round(100 * risk, 3)


def risk_level(score: float) -> str:
    for threshold, label in RISK_BANDS:
        if score >= threshold:
            return label
    return "低风险"


def aggregate_runs(
    df: pd.DataFrame,
    raw_evaluations: List[Dict[str, Any]],
    runs: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    flat_rows: List[Dict[str, Any]] = []

    for ev in raw_evaluations:
        row = {
            "run_id": ev["run_id"],
            "row_id": ev["row_id"],
            "任务拆解": "；".join(map(str, ev.get("task_summary", []))),
            "信息充分度": ev["data_sufficiency"],
            "不确定性说明": ev["uncertainty_note"],
        }
        for dim in DIMENSIONS:
            row[dim] = ev["scores"][dim]["score"]
            row[f"{dim}_证据"] = ev["scores"][dim]["evidence"]
        row["单次风险指数"] = calculate_risk_from_scores(
            {dim: row[dim] for dim in DIMENSIONS}
        )
        flat_rows.append(row)

    raw_df = pd.DataFrame(flat_rows)
    if raw_df.empty:
        raise ValueError("没有可聚合的模型结果")

    summary_rows: List[Dict[str, Any]] = []
    for row_id, group in raw_df.groupby("row_id", sort=True):
        record: Dict[str, Any] = {"row_id": int(row_id)}

        for dim in DIMENSIONS:
            record[dim] = round(float(group[dim].median()), 3)
            record[f"{dim}_运行标准差"] = round(float(group[dim].std(ddof=0)), 3)
            # 证据采用第一个非空值，原始明细表中保留每次证据。
            evidence = next(
                (x for x in group[f"{dim}_证据"].astype(str) if x.strip()),
                "",
            )
            record[f"{dim}_证据"] = evidence

        record["信息充分度"] = round(float(group["信息充分度"].median()), 3)
        record["任务拆解"] = next(
            (x for x in group["任务拆解"].astype(str) if x.strip()),
            "",
        )
        record["不确定性说明"] = "；".join(
            sorted(
                {
                    x.strip()
                    for x in group["不确定性说明"].astype(str)
                    if x.strip()
                }
            )
        )
        run_risks = group["单次风险指数"].astype(float)
        record["运行间风险标准差"] = round(float(run_risks.std(ddof=0)), 3)
        record["最终风险指数"] = calculate_risk_from_scores(
            {dim: record[dim] for dim in DIMENSIONS}
        )
        record["风险等级"] = risk_level(record["最终风险指数"])

        if record["信息充分度"] < 3:
            record["稳定性等级"] = "低"
        elif record["运行间风险标准差"] <= 4:
            record["稳定性等级"] = "高"
        elif record["运行间风险标准差"] <= 8:
            record["稳定性等级"] = "中"
        else:
            record["稳定性等级"] = "低"

        summary_rows.append(record)

    summary = pd.DataFrame(summary_rows)
    summary = df.merge(summary, on="row_id", how="left")
    return summary, raw_df


def add_sensitivity_analysis(
    summary: pd.DataFrame,
    draws: int,
    seed: int = 20260806,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base = np.array([BASE_WEIGHTS[d] for d in DIMENSIONS], dtype=float)

    # Dirichlet围绕基准权重随机扰动。
    # concentration越大，扰动越小；80对应温和但可观察的权重变化。
    weight_draws = rng.dirichlet(base * 80, size=draws)

    sensitivity_records: List[Dict[str, Any]] = []

    for _, row in summary.iterrows():
        x = np.array(
            [
                row["结构化程度"] / 5,
                row["常规重复性"] / 5,
                row["数据与概率处理"] / 5,
                1 - row["复杂判断"] / 5,
                1 - row["人际互动"] / 5,
                1 - row["责任与合规"] / 5,
                1 - row["创新与技能宽度"] / 5,
            ],
            dtype=float,
        )
        scores = 100 * (weight_draws @ x)
        sensitivity_records.append(
            {
                "row_id": int(row["row_id"]),
                "敏感性均值": round(float(scores.mean()), 3),
                "敏感性标准差": round(float(scores.std(ddof=0)), 3),
                "风险指数P05": round(float(np.quantile(scores, 0.05)), 3),
                "风险指数P95": round(float(np.quantile(scores, 0.95)), 3),
                "等级保持率": round(
                    float(
                        np.mean(
                            [risk_level(float(s)) == row["风险等级"] for s in scores]
                        )
                    ),
                    4,
                ),
            }
        )

    sensitivity_df = pd.DataFrame(sensitivity_records)
    result = summary.merge(sensitivity_df, on="row_id", how="left")

    weight_df = pd.DataFrame(weight_draws, columns=DIMENSIONS)
    weight_stats = pd.DataFrame(
        {
            "维度": DIMENSIONS,
            "基准权重": [BASE_WEIGHTS[d] for d in DIMENSIONS],
            "模拟权重均值": [weight_df[d].mean() for d in DIMENSIONS],
            "模拟权重标准差": [weight_df[d].std(ddof=0) for d in DIMENSIONS],
        }
    )
    return result, weight_stats


# ============================================================
# 4. 结果文件输出
# ============================================================

def build_model_notes() -> pd.DataFrame:
    rows = [
        ["指标性质", "相对风险指数（0—100），不是现实替代概率。"],
        ["分析层级", "招聘文本中的岗位任务，而不是只按岗位名称判断。"],
        ["模型职责", "DeepSeek负责任务拆解、维度评分和证据提取。"],
        ["计算职责", "Python按固定公开权重计算风险，模型不能自行决定总分。"],
        ["重复评估", "默认独立运行3次，各维度取中位数。"],
        ["稳健性", "计算运行间标准差，并对权重进行Dirichlet随机扰动。"],
        ["结构化程度", "规则和输入输出越明确，分数越高。"],
        ["常规重复性", "例行、重复、批量任务越多，分数越高。"],
        ["数据与概率处理", "预测、分类、识别、监控和大规模数据处理越强，分数越高。"],
        ["复杂判断", "有限信息、冲突目标、例外处理和重大专业判断越多，分数越高。"],
        ["人际互动", "沟通、谈判、需求理解、跨部门协调越多，分数越高。"],
        ["责任与合规", "审批、审计、监管、法律与最终责任越强，分数越高。"],
        ["创新与技能宽度", "研究、架构、创造性设计和跨领域知识越强，分数越高。"],
        [
            "风险公式",
            "100×[0.18S+0.17R+0.15D+0.17(1-J)+0.10(1-I)+0.15(1-A)+0.08(1-B)]，各维度先除以5。",
        ],
        ["分级", "低[0,20)，中低[20,40)，中[40,60)，高[60,80)，极高[80,100]。"],
        ["重要限制", "结果受招聘文本完整度、模型版本、提示词和权重设定影响，应作为比较工具而非精确预测。"],
    ]
    return pd.DataFrame(rows, columns=["项目", "说明"])


def save_excel(
    summary: pd.DataFrame,
    raw_df: pd.DataFrame,
    invalid: pd.DataFrame,
    weight_stats: pd.DataFrame,
    output_path: Path,
) -> None:
    distribution = (
        summary["风险等级"]
        .value_counts()
        .reindex(["极高风险", "高风险", "中风险", "中低风险", "低风险"], fill_value=0)
        .rename_axis("风险等级")
        .reset_index(name="岗位数")
    )
    distribution["占比"] = distribution["岗位数"] / max(1, len(summary))

    with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
        summary.sort_values("最终风险指数", ascending=False).to_excel(
            writer, sheet_name="岗位风险结果", index=False
        )
        raw_df.to_excel(writer, sheet_name="三次评分明细", index=False)
        distribution.to_excel(writer, sheet_name="风险分布", index=False)
        build_model_notes().to_excel(writer, sheet_name="模型说明", index=False)
        weight_stats.to_excel(writer, sheet_name="权重敏感性", index=False)
        invalid.to_excel(writer, sheet_name="数据质量问题", index=False)

        workbook = writer.book
        header_fmt = workbook.add_format(
            {
                "bold": True,
                "font_color": "white",
                "bg_color": "#1F4E78",
                "border": 1,
                "align": "center",
                "valign": "vcenter",
            }
        )
        text_fmt = workbook.add_format({"text_wrap": True, "valign": "top"})
        percent_fmt = workbook.add_format({"num_format": "0.0%"})

        for sheet_name, df_out in {
            "岗位风险结果": summary,
            "三次评分明细": raw_df,
            "风险分布": distribution,
            "模型说明": build_model_notes(),
            "权重敏感性": weight_stats,
            "数据质量问题": invalid,
        }.items():
            ws = writer.sheets[sheet_name]
            ws.freeze_panes(1, 0)
            ws.autofilter(0, 0, max(0, len(df_out)), max(0, len(df_out.columns) - 1))
            ws.set_row(0, 26, header_fmt)
            ws.set_column(0, len(df_out.columns) - 1, 14)
            for col_idx, col_name in enumerate(df_out.columns):
                width = 14
                if any(k in str(col_name) for k in ["业务内容", "能力要求", "证据", "说明", "任务拆解", "不确定性"]):
                    width = 34
                elif any(k in str(col_name) for k in ["公司", "岗位名称", "岗位类别"]):
                    width = 22
                ws.set_column(col_idx, col_idx, width, text_fmt)

        ws_dist = writer.sheets["风险分布"]
        ws_dist.set_column(2, 2, 12, percent_fmt)

        ws_result = writer.sheets["岗位风险结果"]
        if len(summary) > 0:
            score_col = summary.columns.get_loc("最终风险指数")
            ws_result.conditional_format(
                1,
                score_col,
                len(summary),
                score_col,
                {"type": "3_color_scale"},
            )




# ============================================================
# 5. 主程序
# ============================================================

def run(config: Config) -> None:
    """执行完整的岗位风险评估流程并输出结构化结果。"""
    setup_logging(config.output_dir)
    logging.info("输入文件：%s", config.input_path)
    logging.info(
        "模型=%s, runs=%s, batch_size=%s, sensitivity_draws=%s",
        config.model,
        config.runs,
        config.batch_size,
        config.sensitivity_draws,
    )

    # 1. 数据读取与质量控制
    df, invalid = load_and_clean(config.input_path, config.limit)
    logging.info(
        "有效评分样本=%s，核心字段缺失=%s",
        len(df),
        len(invalid),
    )

    # 2. 建立 API 客户端，并准备输入记录
    client = create_client()
    records = df[
        [
            "row_id",
            "公司名称",
            "岗位名称",
            "岗位类别",
            "业务内容概述",
            "能力要求",
        ]
    ].to_dict("records")

    # 3. 读取历史缓存，支持断点续跑
    cache_path = config.output_dir / "deepseek_raw_cache.jsonl"
    completed: Dict[tuple[int, int], Dict[str, Any]] = {}

    if config.resume and cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                completed[(int(item["run_id"]), int(item["row_id"]))] = item
        logging.info("从缓存恢复%s条评分", len(completed))

    raw_evaluations: List[Dict[str, Any]] = list(completed.values())

    # 4. 每个岗位独立评价多轮；成功结果立即写入缓存
    for run_id in range(1, config.runs + 1):
        pending = [
            rec
            for rec in records
            if (run_id, int(rec["row_id"])) not in completed
        ]
        logging.info("第%s次评估，待处理%s条", run_id, len(pending))

        for batch_no, batch in enumerate(
            batched(pending, config.batch_size),
            start=1,
        ):
            logging.info(
                "run=%s batch=%s ids=%s",
                run_id,
                batch_no,
                [x["row_id"] for x in batch],
            )
            evaluated = call_deepseek(client, batch, run_id, config)

            with cache_path.open("a", encoding="utf-8") as f:
                for ev in evaluated:
                    ev["run_id"] = run_id
                    raw_evaluations.append(ev)
                    completed[(run_id, int(ev["row_id"]))] = ev
                    f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    # 5. 聚合多轮评分并计算最终风险指数
    summary, raw_df = aggregate_runs(df, raw_evaluations, config.runs)

    # 6. 权重扰动敏感性检验
    summary, weight_stats = add_sensitivity_analysis(
        summary,
        draws=config.sensitivity_draws,
    )

    # 7. 输出结构化 Excel 结果
    output_xlsx = config.output_dir / "AI替代风险评估结果.xlsx"
    save_excel(summary, raw_df, invalid, weight_stats, output_xlsx)

    logging.info("评估完成。")
    logging.info("结果文件：%s", output_xlsx)
    logging.info("原始评分缓存：%s", cache_path)

def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="基于DeepSeek API和招聘文本构建任务级AI替代风险指数"
    )
    parser.add_argument("--input", required=True, help="招聘岗位汇总.xlsx路径")
    repo_root = Path(__file__).resolve().parents[2]
    default_output_dir = repo_root / "outputs" / "part4_ai_risk"
    parser.add_argument(
        "--output-dir",
        default=str(default_output_dir),
        help="结果文件、缓存与日志的输出目录",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("DEEPSEEK_RISK_MODEL", "deepseek-v4-flash"),
        help="DeepSeek模型别名；默认沿用原实验口径，也可通过DEEPSEEK_RISK_MODEL覆盖",
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sensitivity-draws", type=int, default=1000)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs必须大于等于1")
    if not 1 <= args.batch_size <= 10:
        parser.error("--batch-size建议设置为1—10")
    if args.sensitivity_draws < 100:
        parser.error("--sensitivity-draws建议至少100")

    return Config(
        input_path=Path(args.input),
        output_dir=Path(args.output_dir),
        model=args.model,
        runs=args.runs,
        batch_size=args.batch_size,
        limit=args.limit,
        sensitivity_draws=args.sensitivity_draws,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    run(parse_args())
