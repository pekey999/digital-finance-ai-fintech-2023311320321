import os
import json
import time
import re
import pandas as pd
from pathlib import Path
from openai import OpenAI

# ==========================================
# 1. 配置 API Key
#==========================================

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")

if not DEEPSEEK_API_KEY:
    raise RuntimeError("未检测到 DEEPSEEK_API_KEY 环境变量。")

DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")

client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
)

# ==========================================
# 2. 三个完整的 Prompt 模板
# ==========================================

# ---------- 1.0 ----------
PROMPT_BASIC = """
你是一个信息提取助手。请从以下招聘信息中提取指定字段，并以JSON格式输出。
招聘信息：
{招聘信息原文}

需要提取的字段：
- 职位名称
- 薪资范围（如果未明确则填"未公开"）
- 工作地点（如果未明确则填"未知"）
- 技能要求（分为硬技能和软技能两个列表，硬技能指具体技术工具、编程语言等；软技能指沟通、团队协作等）
- 学历要求（如果未明确则填"不限"）
- 经验要求（如果未明确则填"不限"）
- AI相关技术栈要求（指与大模型、机器学习、深度学习、NLP、CV、强化学习、RAG、Agent等相关的技术栈，如果未明确则填[]）

请只输出JSON，不要有其他说明。
"""

# ---------- 2.0 ----------
PROMPT_ENHANCED = """
你是一个专业的招聘信息解析专家。请从以下招聘信息中提取关键信息，并严格按以下JSON格式输出。

## 输出JSON结构
{
  "职位名称": "字符串",
  "薪资范围": "字符串，如'20-30K/月'或'未公开'",
  "工作地点": "字符串，优先从信息中提取城市，如'北京'、'上海'；若没有则填'未知'",
  "技能要求": {
    "硬技能": ["列出具体技术、工具、编程语言、框架等，如Python、Java、PyTorch"],
    "软技能": ["列出沟通、团队协作、问题解决、抗压等能力"]
  },
  "学历要求": "字符串，如'本科'、'硕士'、'不限'",
  "经验要求": "字符串，如'3-5年'、'应届生'、'不限'",
  "AI相关技术栈要求": ["列出与大模型、机器学习、深度学习、NLP、CV、强化学习、RAG、Agent、模型微调、推理优化等相关的技术关键词"]
}

## 解析注意事项
- 薪资范围：如果出现'**K- **K'、'**万'等字样，保留原格式；没有则填'未公开'。
- 工作地点：可从公司名称、岗位描述中的"工作地点"、"base"、"城市"等线索提取；若完全缺失填'未知'。
- 技能要求：硬技能指具体技术名词，软技能指非技术类素质。请仔细区分。
- AI相关技术栈：仅提取与AI直接相关的技术，如LangChain、LlamaIndex、RAG、Agent、Transformer、PyTorch等，不要包含通用后端技术（如Spring Boot）除非明确与AI相关。

以下为待处理的招聘信息：
{招聘信息原文}

请仅输出JSON，不要附加任何解释。
"""

# ---------- 3.0 ----------
PROMPT_FINAL = """
## System Prompt（系统指令）
你是一个严谨的招聘信息结构化提取专家。你的任务是从给定的招聘描述中提取七个字段，并严格遵守以下JSON Schema输出。

## JSON Schema
{
  "type": "object",
  "properties": {
    "职位名称": {"type": "string", "description": "岗位的准确名称"},
    "薪资范围": {"type": "string", "description": "如'20-30K/月'，若未提及则'未公开'"},
    "工作地点": {"type": "string", "description": "城市名，若未提及则'未知'"},
    "技能要求": {
      "type": "object",
      "properties": {
        "硬技能": {"type": "array", "items": {"type": "string"}, "description": "技术工具、编程语言、框架等"},
        "软技能": {"type": "array", "items": {"type": "string"}, "description": "沟通、协作、抗压等非技术能力"}
      },
      "required": ["硬技能", "软技能"]
    },
    "学历要求": {"type": "string", "description": "本科/硕士/博士/不限等"},
    "经验要求": {"type": "string", "description": "如'3-5年'、'应届生'、'不限'"},
    "AI相关技术栈要求": {"type": "array", "items": {"type": "string"}, "description": "与AI模型、框架、应用技术相关的关键词"}
  },
  "required": ["职位名称", "薪资范围", "工作地点", "技能要求", "学历要求", "经验要求", "AI相关技术栈要求"]
}

## 提取规则（请仔细阅读）
1. 职位名称：直接提取，若信息中有多个名称，取最具体的那个。
2. 薪资范围：只保留数字和单位（如K/万），若出现"面议"或未提及，统一填"未公开"。
3. 工作地点：优先从"工作地点"、"base"、"城市"等明确文本线索提取；不得仅根据公司名称推断城市；若无任何明确线索填"未知"。
4. 技能要求：硬技能必须是具体的技术名词（如Python、C++、TensorFlow），软技能是沟通、团队、学习等。避免将业务知识（如"银行业务"）归入硬技能。
5. 学历要求：提取最低学历，如"本科及以上"填"本科"；"硕士及以上"填"硕士"；若提及"优秀者可放宽"仍以最低要求为准；未提及填"不限"。
6. 经验要求：提取年限或应届生标识，如"3-5年"、"5-10年"、"2026届"填"应届生"；未提及填"不限"。
7. AI相关技术栈：只提取与大模型、机器学习、深度学习、NLP、CV、强化学习、RAG、Agent、模型训练/微调/推理优化、Prompt工程、向量数据库等直接相关的技术。通用技术（如Java、MySQL）若未与AI结合不列入此字段。

## 输入招聘信息
{招聘信息原文}

请严格按照上述Schema输出JSON，确保字段完整，不要添加任何额外文本。
"""

# ==========================================
# 3. 核心提取函数
# ==========================================

def extract_fields(description, prompt_template, model=DEEPSEEK_MODEL):
    """调用DeepSeek API提取字段"""
    prompt = prompt_template.replace('{招聘信息原文}', description)
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "你是一个信息提取助手，请严格按照指令输出JSON。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            response_format={"type": "json_object"}  
        )
        content = response.choices[0].message.content
        # 清理可能的markdown代码块
        content = re.sub(r'```json\s*|\s*```', '', content).strip()
        return json.loads(content)
    except Exception as e:
        print(f"  ❌ 提取失败，报错详情：{e}")
        return None
# ==========================================
# 4. 批量处理 Excel 的主函数
# ==========================================

def process_excel(file_path, prompt_template, output_csv):
    """读取Excel，逐行处理，保存结果"""
    # 读取 Excel（自动选第一个有数据的 sheet）
    df = pd.read_excel(file_path, sheet_name=0, header=0)
    
    # 过滤掉岗位名称为空的无效行
    df = df[df['岗位名称'].notna()]
    
    results = []
    total = len(df)
    
    for idx, row in df.iterrows():
        # 组装成一段自然语言，方便模型理解
        raw_info = f"公司：{row['公司名称']}\n岗位：{row['岗位名称']}\n类别：{row['岗位类别']}\n业务概述：{row['业务内容概述']}\n薪资：{row['薪资']}\n能力要求：{row['能力要求']}"
        
        print(f"🔄 正在处理第 {idx+1}/{total} 条: {row['岗位名称']}")
        
        extracted = extract_fields(raw_info, prompt_template)
        if extracted:
            # 把原始数据和提取结果合并
            result = row.to_dict()
            result.update(extracted)
            results.append(result)
            print(f"  ✅ 提取成功")
        else:
            # 如果失败，保留原始数据并标记
            result = row.to_dict()
            result['提取状态'] = '失败'
            results.append(result)
            print(f"  ⚠️ 提取失败，已标记")
        
        time.sleep(1)
    
    # 保存为 CSV
    result_df = pd.DataFrame(results)
    result_df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"\n🎉 结果已保存至: {output_csv}")

# ==========================================
# 5. 启动运行（依次跑三个版本）
# ==========================================

if __name__ == "__main__":
    REPO_ROOT = Path(__file__).resolve().parents[2]
    EXCEL_FILE = REPO_ROOT / "data" / "part3_talent_demand" / "招聘岗位汇总.xlsx"
    OUTPUT_DIR = REPO_ROOT / "outputs" / "part3_talent_demand"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 三个版本依次运行
    versions = [
        ("基础版_basic", PROMPT_BASIC),
        ("进阶版_enhanced", PROMPT_ENHANCED),
        ("最终版_final", PROMPT_FINAL)
    ]
    
    for name, prompt in versions:
        print(f"\n{'='*30}\n开始运行: {name}\n{'='*30}")
        process_excel(
            file_path=EXCEL_FILE,
            prompt_template=prompt,
            output_csv=OUTPUT_DIR / f"output_{name}.csv"
        )
    
    print("\n✅ 全部三个版本运行完毕！请查看生成的 CSV 文件。")