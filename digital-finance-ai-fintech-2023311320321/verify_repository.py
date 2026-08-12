# -*- coding: utf-8 -*-
"""仓库离线完整性自检。

不调用任何外部API，只检查关键文件是否存在、样本数量和若干正式结果口径。
"""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent


def ok(name, condition, detail=""):
    mark = "PASS" if condition else "FAIL"
    print(f"[{mark}] {name}" + (f" — {detail}" if detail else ""))
    if not condition:
        raise AssertionError(name)


# 1. 词库
lexicon_path = ROOT / "data/part2_business_layout/最终词库.json"
with lexicon_path.open("r", encoding="utf-8") as f:
    lexicon = json.load(f)
counts = {x["category"]: len(x["keywords"]) for x in lexicon["categories"]}
ok("最终词库总数", sum(counts.values()) == 347, str(counts))

# 2. 51家公司Embedding标准化TXT
embedding_dir = ROOT / "data/part2_business_layout/embedding_texts"
txt_count = len(list(embedding_dir.glob("*.txt")))
ok("Embedding标准化TXT", txt_count == 51, f"{txt_count}家公司")

# 3. Embedding正式结果
embedding_result = pd.ExcelFile(ROOT / "outputs/part2_business_layout/预训练Embedding语义分析结果.xlsx")
company_scores = pd.read_excel(embedding_result, sheet_name="公司语义得分")
chunk_scores = pd.read_excel(embedding_result, sheet_name="分段语义得分")
ok("Embedding公司结果", len(company_scores) == 51, f"{len(company_scores)}行")
ok("Embedding文本块", len(chunk_scores) == 1921, f"{len(chunk_scores)}行")

# 4. AI产品与财务合并
products = pd.read_excel(ROOT / "outputs/part2_business_layout/AI产品线_清洗版.xlsx")
ok("AI产品记录", len(products) == 166, f"{len(products)}条")
company_col = "公司简称" if "公司简称" in products.columns else "公司名称"
ok("AI产品覆盖公司", products[company_col].nunique() == 33, f"{products[company_col].nunique()}家公司")

merged = pd.read_excel(ROOT / "outputs/part2_business_layout/对比分析_财务+产品_完整数据.xlsx")
ok("财务合并样本", len(merged) == 51, f"{len(merged)}家公司")
ok("合并表AI产品总数", int(merged["AI产品数"].sum()) == 166, f"{int(merged['AI产品数'].sum())}")
ok("合并表有产品公司", int((merged["AI产品数"] > 0).sum()) == 33, f"{int((merged['AI产品数'] > 0).sum())}")

# 5. 招聘与风险
jobs = pd.read_excel(ROOT / "data/part3_talent_demand/招聘岗位汇总.xlsx")
valid_jobs = jobs[jobs["岗位名称"].notna()].copy()
ok("招聘岗位有效样本", len(valid_jobs) == 119, f"{len(valid_jobs)}条（原表保留少量未检索到岗位的占位记录）")

risk = pd.read_excel(ROOT / "outputs/part4_ai_risk/AI替代风险评估结果.xlsx", sheet_name="岗位风险结果")
ok("AI替代风险结果", len(risk) == 119, f"{len(risk)}条")

# 6. QLoRA 95/24与无重叠
qlora_dir = ROOT / "notebooks/part5_bonus/qlora"

def load_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

train = load_jsonl(qlora_dir / "train.jsonl")
test = load_jsonl(qlora_dir / "test.jsonl")
ok("QLoRA训练集", len(train) == 95, f"{len(train)}条")
ok("QLoRA测试集", len(test) == 24, f"{len(test)}条")
train_inputs = {x["input"] for x in train}
test_inputs = {x["input"] for x in test}
ok("QLoRA训练测试无input重叠", len(train_inputs & test_inputs) == 0)

with (qlora_dir / "experiment_config.json").open("r", encoding="utf-8") as f:
    cfg = json.load(f)
ok("QLoRA固定随机种子", cfg.get("seed") == 20260808, str(cfg.get("seed")))

print("\n仓库离线完整性检查通过。需要API的步骤未在本脚本中调用。")
