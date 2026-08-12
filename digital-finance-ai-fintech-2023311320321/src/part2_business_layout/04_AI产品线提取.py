"""
AI金融科技公司产品线深度提取（全量51家）
提示工程 + 稳定性优化
"""

import os
import json
import time
import re
import pandas as pd
from openai import OpenAI

# ============================================================
# 1. 配置区
# ============================================================

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")

# 路径配置（根据你的实际路径修改）
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TXT_FOLDER = os.path.join(REPO_ROOT, "data", "part2_business_layout", "raw_management_txt")
OUTPUT_DIR = os.path.join(REPO_ROOT, "outputs", "part2_business_layout")

# API配置
MODEL = os.getenv("DEEPSEEK_PRODUCT_MODEL", "deepseek-v4-pro")
TEMPERATURE = 0.1  # 低温度保证稳定性（对应3.8节）
MAX_RETRIES = 3  # 单家公司最大重试次数
RETRY_DELAY = 2  # 重试间隔（秒）
API_INTERVAL = 0.5  # 公司之间调用间隔（避免频率限制）

if not DEEPSEEK_API_KEY:
    raise RuntimeError("未检测到 DEEPSEEK_API_KEY 环境变量。")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. 初始化客户端
# ============================================================

client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
)

# ============================================================
# 3. 系统提示词（任务分解 + 规则约束）
# ============================================================

SYSTEM_PROMPT = """你是一名熟悉金融科技、人工智能和上市公司年报的行业研究分析师。

【任务目标】
根据用户提供的上市公司年报文本，识别其中明确披露的人工智能（AI）相关产品、服务、平台、系统或解决方案，并转换为结构化JSON。你的任务是信息提取，不得根据行业常识补充或猜测。

【识别范围】
可提取明确命名的AI产品、平台、系统、解决方案、智能服务，以及与大模型、机器学习、深度学习、智能体、知识图谱、智能风控、智能投研、智能营销、智能客服、计算机视觉、自然语言处理等AI技术直接相关且具有独立产品形态的项目。

【排除规则】
不得把一般技术概念、战略性描述、未形成具体产品形态的能力表述、与AI无直接关系的普通软件/硬件、文本中未出现的产品或同一产品的重复表述作为独立产品。证据不足时宁可不提取。

【任务分解】
1. 识别具体AI产品/服务/平台/系统/解决方案；
2. 判断候选对象是否具有明确产品形态；
3. 同一产品多次出现时合并为一条；
4. 判断主要技术类别：大模型、智能风控、智能支付、数据智能、智能投研、智能营销、智能客服、AI安全、计算机视觉、基础设施、智能体、知识图谱、其他；
5. 判断商业化状态：已落地、研发中、未披露。

【字段要求】
每个产品必须且只能包含：产品名称、产品描述、技术类别、商业化状态。产品名称尽量保持年报原名；产品描述不得添加原文不存在的信息。

【输出格式】
必须且只能输出合法JSON，不得输出Markdown、分析过程或解释文字。若无符合条件产品，返回 {\"results\":[]}。
{
  \"results\": [
    {
      \"产品名称\": \"\",
      \"产品描述\": \"\",
      \"技术类别\": \"\",
      \"商业化状态\": \"已落地/研发中/未披露\"
    }
  ]
}
"""


# ============================================================
# 4. 获取所有公司名单（自动读取文件夹）
# ============================================================

def parse_company_from_filename(filename):
    """从年报TXT文件名中稳健提取公司简称，兼容SZ/SH及“提取自+日期”前缀。"""
    stem = os.path.splitext(os.path.basename(filename))[0]
    stem = re.sub(r'^提取自(?:\d{4}-\d{2}-\d{2}-)?', '', stem)
    m = re.search(r'\d{6}\.(?:SZ|SH)-(.+?)(?:-2025年年度报告|$)', stem, flags=re.I)
    if m:
        return m.group(1).replace('管理层', '').strip()
    stem = re.sub(r'^\d{6}\.(?:SZ|SH)-', '', stem, flags=re.I)
    stem = re.sub(r'-2025年年度报告.*$', '', stem)
    return stem.replace('管理层', '').strip()


def get_all_companies():
    """自动读取TXT文件夹，提取公司简称。"""
    if not os.path.isdir(TXT_FOLDER):
        raise FileNotFoundError(
            f"未找到AI产品提取输入目录：{TXT_FOLDER}\n"
            "请将正式实验使用的‘清洗后_公司年报第三节文本’放入 "
            "data/part2_business_layout/raw_management_txt/。"
        )
    companies = []
    for filename in os.listdir(TXT_FOLDER):
        if filename.lower().endswith('.txt'):
            name = parse_company_from_filename(filename)
            if name and len(name) >= 2:
                companies.append(name)
    return sorted(set(companies))


# ============================================================
# 5. API调用函数（含重试机制）
# ============================================================

def call_deepseek_with_retry(company_name, text, max_retries=MAX_RETRIES):
    """带重试的API调用"""
    # 截取前8000字符（足够覆盖第三节核心内容，且控制成本）
    truncated_text = text[:8000]

    user_prompt = f"""请分析【{company_name}】的年报第三节文本，提取AI相关产品：

【文本】：
{truncated_text}
"""

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=TEMPERATURE,
                max_tokens=4096,
                response_format={"type": "json_object"},
                timeout=60
            )
            raw = response.choices[0].message.content

            # 验证JSON是否有效
            data = json.loads(raw)
            if "results" in data and isinstance(data["results"], list):
                return data

            # 尝试兼容其他格式
            if isinstance(data, list):
                return {"results": data}

            print(f"    ⚠️ 返回格式异常 (尝试 {attempt + 1}/{max_retries})")

        except json.JSONDecodeError:
            print(f"    ⚠️ JSON解析失败 (尝试 {attempt + 1}/{max_retries})")
        except Exception as e:
            print(f"    ❌ API错误: {e} (尝试 {attempt + 1}/{max_retries})")

        if attempt < max_retries - 1:
            time.sleep(RETRY_DELAY * (attempt + 1))

    return {"results": []}  # 全部重试失败返回空


# ============================================================
# 6. 主程序：全量提取51家
# ============================================================

def main():
    print("=" * 70)
    print("🚀 AI产品线全量提取（51家金融科技公司）")
    print("   方法：DeepSeek API（任务分解 + 规则约束 + JSON结构化输出）")
    print("   对应教材：3.6节 提示工程 + 3.8节 稳定性优化")
    print("=" * 70)

    # 获取所有公司
    companies = get_all_companies()
    print(f"\n📁 共发现 {len(companies)} 家公司的txt文件")

    # 输出文件
    json_path = os.path.join(OUTPUT_DIR, "AI产品线_全量51家.json")
    excel_path = os.path.join(OUTPUT_DIR, "AI产品线_全量51家.xlsx")

    # 加载已有结果（断点续传）
    all_results = {}
    if os.path.exists(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            all_results = json.load(f)
        print(f"📂 加载已有进度: {len(all_results)} 家已处理")

    # 统计变量
    total_products = 0
    companies_with_products = 0

    # 逐家处理
    for idx, company in enumerate(companies, 1):
        print(f"\n▶ [{idx}/{len(companies)}] {company}")

        # 跳过已处理的
        if company in all_results:
            count = len(all_results[company].get("results", []))
            print(f"  ⏭️ 已处理 (提取到 {count} 个产品)")
            total_products += count
            if count > 0:
                companies_with_products += 1
            continue

        # 读取文本
        txt_path = None
        for fname in os.listdir(TXT_FOLDER):
            if fname.endswith('.txt') and company in fname:
                txt_path = os.path.join(TXT_FOLDER, fname)
                break

        if not txt_path:
            print(f"  ❌ 未找到对应的txt文件")
            all_results[company] = {"results": [], "error": "文件未找到"}
            continue

        with open(txt_path, 'r', encoding='utf-8') as f:
            text = f.read()

        if len(text) < 100:
            print(f"  ⚠️ 文本过短 ({len(text)}字符)，跳过")
            all_results[company] = {"results": [], "error": "文本过短"}
            continue

        # 调用API
        print(f"  📤 调用API... (文本长度: {len(text)}字符)")
        result = call_deepseek_with_retry(company, text)

        products = result.get("results", [])
        count = len(products)

        # 保存结果
        all_results[company] = {
            "results": products,
            "提取时间": time.strftime("%Y-%m-%d %H:%M:%S"),
            "文本长度": len(text)
        }

        # 立即保存进度（断点续传关键）
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

        print(f"  ✅ 提取到 {count} 个产品")
        for p in products[:5]:  # 打印前5个产品名
            name = p.get("产品名称", "未知")
            category = p.get("技术类别", "")
            print(f"     📌 {name} ({category})")
        if count > 5:
            print(f"     ... 共{count}个产品")

        total_products += count
        if count > 0:
            companies_with_products += 1

        # API调用间隔
        time.sleep(API_INTERVAL)

    # ============================================================
    # 7. 导出Excel（结构化）
    # ============================================================

    print("\n" + "=" * 70)
    print("📊 导出结构化数据...")

    rows = []
    for company, data in all_results.items():
        if "error" in data:
            continue
        for p in data.get("results", []):
            rows.append({
                "公司名称": company,
                "产品名称": p.get("产品名称", ""),
                "产品描述": p.get("产品描述", ""),
                "技术类别": p.get("技术类别", ""),
                "商业化状态": p.get("商业化状态", "未披露")
            })

    if rows:
        df = pd.DataFrame(rows)
        df.to_excel(excel_path, index=False)
        print(f"  ✅ Excel已导出: {excel_path}")
        print(f"  📊 共 {len(rows)} 条产品记录，覆盖 {df['公司名称'].nunique()} 家公司")
    else:
        print("  ⚠️ 无产品数据")

    # ============================================================
    # 8. 统计报告
    # ============================================================

    print("\n" + "=" * 70)
    print("📈 统计报告")
    print(f"  总处理公司数: {len(all_results)}")
    print(f"  有AI产品的公司: {companies_with_products}")
    print(f"  总产品数: {total_products}")
    print(f"  平均每家公司: {total_products / len(all_results):.1f} 个")
    print(f"\n📁 JSON文件: {json_path}")
    print(f"📁 Excel文件: {excel_path}")
    print("\n🎉 全量提取完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()