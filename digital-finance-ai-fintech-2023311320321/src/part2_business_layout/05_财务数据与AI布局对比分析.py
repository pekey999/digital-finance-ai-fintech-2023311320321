# -*- coding: utf-8 -*-
"""财务数据与AI产品布局的描述性比较。

优先使用 raw 财务数据 + AI产品线重新合并；如果 raw 财务数据未提供，
则直接读取仓库中已保存的合并结果进行统计复核。
"""
from pathlib import Path
import pandas as pd
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "part2_business_layout"
OUTPUT_DIR = REPO_ROOT / "outputs" / "part2_business_layout"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RAW_FINANCE = DATA_DIR / "公司财务数据_提取.xlsx"  # 若需从头复现合并，请补充此文件
PRODUCT_FILE = OUTPUT_DIR / "AI产品线_清洗版.xlsx"
MERGED_FILE = OUTPUT_DIR / "对比分析_财务+产品_完整数据.xlsx"

NAME_MAP = {
    "ST信源": "北信源",
    "ST荣科": "荣科科技",
}


def build_merged():
    if not RAW_FINANCE.exists():
        if MERGED_FILE.exists():
            print(f"未发现原始财务表，直接复核现有合并结果：{MERGED_FILE}")
            return pd.read_excel(MERGED_FILE)
        raise FileNotFoundError(f"缺少 {RAW_FINANCE}，且无现成合并结果。")

    finance = pd.read_excel(RAW_FINANCE)
    products = pd.read_excel(PRODUCT_FILE)
    finance["匹配简称"] = finance["证券简称"].replace(NAME_MAP)
    product_count = products.groupby("公司简称").size().reset_index(name="AI产品数")
    merged = finance.merge(product_count, left_on="匹配简称", right_on="公司简称", how="left")
    merged["AI产品数"] = merged["AI产品数"].fillna(0).astype(int)

    # 与正式报告口径一致的硬检查
    if int(merged["AI产品数"].sum()) != 166:
        raise AssertionError(f"AI产品总数异常：{merged['AI产品数'].sum()}，预期166。")
    if int((merged["AI产品数"] > 0).sum()) != 33:
        raise AssertionError(f"有AI产品公司数异常：{(merged['AI产品数'] > 0).sum()}，预期33。")

    merged.to_excel(MERGED_FILE, index=False)
    return merged


def summarize(df: pd.DataFrame):
    df = df.copy()
    df["研发费用占比(%)"] = pd.to_numeric(df["研发费用占比(%)"], errors="coerce")
    if "研发费用(亿)" in df.columns:
        df["研发费用(亿)"] = pd.to_numeric(df["研发费用(亿)"], errors="coerce")
    print("=" * 72)
    print("财务特征与AI产品布局：描述性统计")
    print("=" * 72)
    print(f"样本公司：{len(df)}")
    print(f"有AI产品公司：{(df['AI产品数'] > 0).sum()} / {len(df)} ({(df['AI产品数'] > 0).mean()*100:.1f}%)")
    print(f"AI产品总数：{df['AI产品数'].sum()}")
    print(f"全样本平均AI产品数：{df['AI产品数'].mean():.2f}")

    top10 = df.nlargest(10, "总资产(亿)")
    print(f"资产Top10平均AI产品数：{top10['AI产品数'].mean():.2f}")

    profit = df[df["归母净利润(亿)"] > 0]
    loss = df[df["归母净利润(亿)"] < 0]
    print(f"盈利公司平均AI产品数：{profit['AI产品数'].mean():.2f}")
    print(f"亏损公司平均AI产品数：{loss['AI产品数'].mean():.2f}")

    high_rd = df[df["研发费用占比(%)"] > 15]
    low_rd = df[df["研发费用占比(%)"] <= 15]
    print(f"研发占比>15%组平均AI产品数：{high_rd['AI产品数'].mean():.2f}")
    print(f"研发占比<=15%组平均AI产品数：{low_rd['AI产品数'].mean():.2f}")

    st = df[df["证券简称"].astype(str).str.contains("ST", na=False)]
    non_st = df[~df["证券简称"].astype(str).str.contains("ST", na=False)]
    print(f"ST公司平均AI产品数：{st['AI产品数'].mean():.2f}")
    print(f"非ST公司平均AI产品数：{non_st['AI产品数'].mean():.2f}")

    # 仅报告相关性，不作因果解释
    if "研发费用(亿)" in df.columns:
        print(f"研发费用与AI产品数Spearman相关：{df[['研发费用(亿)','AI产品数']].corr(method='spearman').iloc[0,1]:.3f}")
    print(f"研发费用占比与AI产品数Spearman相关：{df[['研发费用占比(%)','AI产品数']].corr(method='spearman').iloc[0,1]:.3f}")


if __name__ == "__main__":
    summarize(build_merged())
