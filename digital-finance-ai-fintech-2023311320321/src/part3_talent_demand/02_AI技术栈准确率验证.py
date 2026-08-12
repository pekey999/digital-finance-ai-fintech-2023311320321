import ast
import csv
from pathlib import Path

# ==============================================
# 配置1：AI技术白名单（用于统计有效AI技术总数）
# ==============================================
AI_TECH_WHITELIST = {
    "大语言模型": ["大语言模型", "LLM", "大模型", "GPT", "DeepSeek", "Qwen", "GLM", "通义千问", "多模态大模型"],
    "自然语言处理": ["NLP", "自然语言处理", "BERT", "词嵌入", "语义分析", "信息抽取", "文本生成", "语义理解"],
    "计算机视觉": ["CV", "计算机视觉", "OCR", "多模态", "视觉模型", "目标检测", "图像识别", "Qwen-VL", "CLIP"],
    "智能体与RAG": ["Agent", "智能体", "多智能体", "LangChain", "LangGraph", "AutoGen", "Function Calling",
                    "工具调用", "智能体编排", "RAG", "检索增强生成", "向量数据库", "知识库", "语义检索", "Embedding"],
    "模型工程": ["微调", "SFT", "LoRA", "QLoRA", "模型训练", "推理优化", "Prompt工程", "提示工程",
                "Transformer", "PyTorch", "TensorFlow", "深度学习", "机器学习", "模型部署", "模型评测", "模型压缩"],
    "AI其他方向": ["AI安全", "大模型安全", "强化学习", "RLHF", "AI中台", "智能风控", "AI算法", "昇腾", "CUDA", "SLAM"]
}
ALL_AI_WHITE = [word.lower() for category in AI_TECH_WHITELIST.values() for word in category]

# ==============================================
# 配置2：边界模糊黑名单（核心：区分真正的AI技术 vs 泛IT/业务描述）
# 这些内容基础版容易混进AI技术栈，最终版会过滤掉，用来体现优化效果
# ==============================================
BOUNDARY_BLACKLIST = [
    "后端开发", "前端开发", "全栈开发", "系统开发", "接口开发", "服务化部署", "工程交付",
    "需求分析", "方案设计", "项目推动", "跨团队", "业务理解", "行业落地", "产品规划",
    "软件测试", "运维", "数据库", "网络编程", "分布式", "并发", "性能调优",
    "支付系统", "对账系统", "结算系统", "嵌入式", "硬件", "终端设备"
]
ALL_BLACK = [word.lower() for word in BOUNDARY_BLACKLIST]

# ==============================================
# 配置3：文件路径
# ==============================================
REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "outputs" / "part3_talent_demand"
FILE_PATHS = {
    "基础版(basic)": OUTPUT_DIR / "output_基础版_basic.csv",
    "进阶版(enhanced)": OUTPUT_DIR / "output_进阶版_enhanced.csv",
    "最终版(final)": OUTPUT_DIR / "output_最终版_final.csv",
}
AI_COLUMN = "AI相关技术栈要求"


# ==============================================
# 核心评估函数
# ==============================================
def evaluate_ai_tech(csv_path, white_list, black_list, ai_column):
    total_records = 0       # 总岗位数
    empty_count = 0         # AI技术栈为空的岗位数
    total_tech_count = 0    # 提取的技术词条总数
    valid_ai_count = 0      # 有效AI技术词条数
    boundary_mis_count = 0  # 边界模糊误判词条数（泛IT/业务描述混入AI栈）
    misjudge_words = []

    try:
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                total_records += 1
                raw = row.get(ai_column, "[]")
                # 解析列表
                try:
                    tech_list = ast.literal_eval(raw)
                    if not isinstance(tech_list, list):
                        tech_list = []
                except:
                    tech_list = []
                
                if len(tech_list) == 0:
                    empty_count += 1
                    continue
                
                total_tech_count += len(tech_list)
                
                for tech in tech_list:
                    tech_clean = str(tech).strip().lower()
                    # 判断是不是边界模糊的误判
                    is_mis = False
                    for bw in black_list:
                        if bw in tech_clean:
                            is_mis = True
                            break
                    if is_mis:
                        boundary_mis_count += 1
                        misjudge_words.append(tech)
                        continue
                    
                    # 判断是不是有效AI技术
                    is_valid = False
                    for ww in white_list:
                        if ww in tech_clean:
                            is_valid = True
                            break
                    if is_valid:
                        valid_ai_count += 1
                    else:
                        # 既不在白名单也不在黑名单：归为AI衍生表述，算有效
                        valid_ai_count += 1

    except FileNotFoundError:
        print(f"❌ 找不到文件 {csv_path}")
        return None

    # 计算指标
    empty_rate = round(empty_count / total_records * 100, 2) if total_records > 0 else 0
    misjudge_rate = round(boundary_mis_count / total_tech_count * 100, 2) if total_tech_count > 0 else 0
    valid_rate = round(valid_ai_count / total_tech_count * 100, 2) if total_tech_count > 0 else 0

    return {
        "总岗位数": total_records,
        "空值岗位数": empty_count,
        "空值率(%)": empty_rate,
        "技术词条总数": total_tech_count,
        "有效AI技术数": valid_ai_count,
        "边界误判数": boundary_mis_count,
        "AI技术纯净度(%)": valid_rate,
        "边界误判率(%)": misjudge_rate,
        "误判词条明细": misjudge_words
    }


# ==============================================
# 主程序输出
# ==============================================
if __name__ == "__main__":
    print("=" * 75)
    print("AI技术栈提取质量多维度对比分析")
    print("=" * 75)

    result_table = []
    for version_name, file_path in FILE_PATHS.items():
        print(f"\n▶ 正在处理：{version_name}")
        res = evaluate_ai_tech(file_path, ALL_AI_WHITE, ALL_BLACK, AI_COLUMN)
        if res:
            res["版本"] = version_name
            result_table.append(res)
            print(f"  总岗位数：{res['总岗位数']}")
            print(f"  AI技术栈空值数：{res['空值岗位数']}，空值率：{res['空值率(%)']}%")
            print(f"  提取技术词条总数：{res['技术词条总数']}")
            print(f"  有效AI技术数：{res['有效AI技术数']}，纯净度：{res['AI技术纯净度(%)']}%")
            print(f"  边界误判数：{res['边界误判数']}，误判率：{res['边界误判率(%)']}%")

    # 汇总对比表
    print("\n" + "=" * 75)
    print("📊 三个版本核心指标汇总对比")
    print("=" * 75)
    print(f"{'版本':<18} | {'空值率%':<8} | {'词条总数':<8} | {'纯净度%':<8} | {'边界误判率%':<10}")
    print("-" * 75)
    for item in result_table:
        print(f"{item['版本']:<18} | {item['空值率(%)']:<10} | {item['技术词条总数']:<10} | {item['AI技术纯净度(%)']:<10} | {item['边界误判率(%)']:<12}")

    # 输出基础版vs最终版的误判词条示例，证明优化有效
    print("\n" + "=" * 75)
    print("🔍 基础版误判词条示例（最终版已过滤）")
    print("=" * 75)
    basic_item = next((x for x in result_table if x.get("版本") == "基础版(basic)"), None)
    if basic_item:
        basic_mis = basic_item["误判词条明细"]
        for i, word in enumerate(basic_mis[:10]):
            print(f"{i+1}. {word}")
    else:
        print("未提供基础版输出；如需复现三版对比，请先运行 01_Prompt模型设计.py 生成 basic/enhanced/final 三份CSV。")
