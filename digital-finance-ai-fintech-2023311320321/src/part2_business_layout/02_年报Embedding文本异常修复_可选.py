# -*- coding: utf-8 -*-
"""可选工具：对少数标准化异常公司，从管理层PDF重新提取第三节并替换TXT。

该脚本不是主分析的必跑步骤。它需要用户自行提供：
- data/part2_business_layout/raw_management_pdfs/
- data/part2_business_layout/公司年报_Embedding标准化文本_V2.xlsx

仓库默认直接提供最终标准化TXT和最终审计表，因此普通复现可跳过本脚本。
"""
from pathlib import Path
import re
import shutil

import pymupdf
import pandas as pd


# ============================================================
# 0. 路径配置
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = REPO_ROOT / "data" / "part2_business_layout"

PDF_DIR = BASE_DIR / "raw_management_pdfs"

EMBEDDING_DIR = (
    BASE_DIR
    / "embedding_texts"
)

OLD_EXCEL = (
    BASE_DIR
    / "公司年报_Embedding标准化文本_V2.xlsx"
)

NEW_EXCEL = (
    BASE_DIR
    / "公司年报_Embedding标准化文本.xlsx"
)

# 是否备份被替换的旧TXT
# 想保持文件夹干净就 False
MAKE_BACKUP = False

BACKUP_DIR = (
    BASE_DIR
    / "embedding_texts_backup"
)


# ============================================================
# 1. 基础检查
# ============================================================

if not PDF_DIR.exists():
    raise FileNotFoundError(
        f"PDF目录不存在：\n{PDF_DIR}"
    )

if not EMBEDDING_DIR.exists():
    raise FileNotFoundError(
        f"Embedding标准化文本目录不存在：\n{EMBEDDING_DIR}"
    )

if not OLD_EXCEL.exists():
    raise FileNotFoundError(
        f"找不到原Excel：\n{OLD_EXCEL}"
    )

if MAKE_BACKUP:
    BACKUP_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# 2. 提取股票代码和公司简称
# ============================================================

def parse_company_info(name):
    """
    例如：

    提取自300803.SZ-指南针-2025年年度报告
    300674.SZ-宇信科技-2025年年度报告管理层

    返回：
    ticker = 300803.SZ
    company = 指南针
    """

    name = str(name)

    ticker_match = re.search(
        r"(\d{6}\.(?:SZ|SH))",
        name,
        flags=re.I
    )

    ticker = (
        ticker_match.group(1).upper()
        if ticker_match
        else ""
    )

    company = ""

    if ticker:

        # 股票代码之后的公司名称
        pattern = (
            re.escape(ticker)
            + r"\s*-\s*(.+?)"
            + r"(?:-\s*20\d{2}年年度报告|$)"
        )

        m = re.search(
            pattern,
            name,
            flags=re.I
        )

        if m:
            company = m.group(1).strip()

    # 如果没解析出来，尝试备用规则
    if not company:

        temp = re.sub(
            r"^提取自(?:20\d{2}-\d{2}-\d{2}-)?",
            "",
            name
        )

        temp = re.sub(
            r"\d{6}\.(?:SZ|SH)-",
            "",
            temp,
            flags=re.I
        )

        temp = re.split(
            r"-20\d{2}年年度报告",
            temp
        )[0]

        company = temp.strip()

    return ticker, company


# ============================================================
# 3. 找对应PDF
# ============================================================

def find_pdf(ticker, company):

    pdf_files = list(
        PDF_DIR.rglob("*.pdf")
    )

    # 第一优先：股票代码
    if ticker:

        candidates = [
            p for p in pdf_files
            if ticker.lower()
            in p.name.lower()
        ]

        if candidates:
            return candidates[0]

        # 只按6位数字再找一次
        code = ticker[:6]

        candidates = [
            p for p in pdf_files
            if code in p.name
        ]

        if candidates:
            return candidates[0]

    # 第二优先：公司简称
    normalized_company = (
        company
        .replace(" ", "")
        .replace("*", "")
    )

    candidates = []

    for p in pdf_files:

        normalized_name = (
            p.name
            .replace(" ", "")
            .replace("*", "")
        )

        if (
            normalized_company
            and normalized_company in normalized_name
        ):
            candidates.append(p)

    if candidates:
        return candidates[0]

    return None


# ============================================================
# 4. PDF转文本
# ============================================================

def pdf_to_text(pdf_path):

    doc = pymupdf.open(pdf_path)

    pages = []

    for page_number, page in enumerate(
        doc,
        start=1
    ):

        text = page.get_text(
            "text",
            sort=True
        )

        pages.append(text)

    doc.close()

    return "\n".join(pages)


# ============================================================
# 5. 从管理层PDF里截取完整第三节
# ============================================================

def extract_third_section(text):

    text = (
        text
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\x0c", "\n")
    )

    # --------------------------------------------------------
    # 找真正的“第三节 管理层讨论与分析”
    # 优先要求它是单独一行
    # --------------------------------------------------------

    patterns = [
        r"(?m)^\s*第三节\s*管理层讨论与分析\s*$",
        r"第三节\s*管理层讨论与分析",
    ]

    start_match = None

    for p in patterns:

        start_match = re.search(
            p,
            text
        )

        if start_match:
            break

    if not start_match:
        raise ValueError(
            "未找到“第三节 管理层讨论与分析”"
        )

    start = start_match.start()

    # --------------------------------------------------------
    # 找第三节后的第四节
    # 必须是行首标题，避免误识别正文引用
    # --------------------------------------------------------

    after_text = text[
        start_match.end():
    ]

    fourth_match = re.search(
        r"(?m)^\s*第四节\s+[^\n]{1,80}\s*$",
        after_text
    )

    if fourth_match:

        end = (
            start_match.end()
            + fourth_match.start()
        )

        section = text[start:end]

    else:

        # 当前PDF可能只截到了管理层部分
        # 没带第四节
        section = text[start:]

    return section.strip()


# ============================================================
# 6. 基础清洗
# ============================================================

def basic_clean(text):

    text = (
        text
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\x0c", "\n")
        .replace("\u3000", " ")
    )

    # --------------------------------------------------------
    # 删除年报页眉
    # --------------------------------------------------------

    text = re.sub(
        r"(?m)^\s*20\d{2}年年度报告(?:全文)?\s*$",
        "",
        text
    )

    # --------------------------------------------------------
    # 删除独立页码
    # --------------------------------------------------------

    text = re.sub(
        r"(?m)^\s*\d{1,3}\s*$",
        "",
        text
    )

    text = re.sub(
        r"(?m)^\s*第\s*\d+\s*页\s*$",
        "",
        text
    )

    # --------------------------------------------------------
    # 空格和空行
    # --------------------------------------------------------

    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()


# ============================================================
# 7. 判断标题
# ============================================================

def is_heading(line):

    line = line.strip()

    patterns = [

        r"^[一二三四五六七八九十百]+、",

        r"^[（(][一二三四五六七八九十百]+[）)]",

        r"^\d+\s*[、.．]",

        r"^[①②③④⑤⑥⑦⑧⑨⑩]",

        r"^第三节\s*管理层讨论与分析"
    ]

    return any(
        re.match(
            p,
            line
        )
        for p in patterns
    )


# ============================================================
# 8. 修复PDF断行
# ============================================================

def repair_linebreaks(text):

    lines = [
        re.sub(
            r"\s+",
            " ",
            x
        ).strip()
        for x in text.splitlines()
        if x.strip()
    ]

    result = []

    for line in lines:

        if not result:

            result.append(line)
            continue

        previous = result[-1]

        # 当前行为标题
        if is_heading(line):

            result.append(line)
            continue

        # 上一行为标题
        if is_heading(previous):

            result.append(line)
            continue

        # 上一句有明显结束符
        if re.search(
            r"[。！？；：.!?;]$",
            previous
        ):

            result.append(line)

        else:

            # 普通PDF硬换行直接拼接
            result[-1] = (
                previous + line
            )

    return "\n".join(result)


# ============================================================
# 9. 通用辅助函数
# ============================================================

def find_line(
    lines,
    patterns,
    start=0
):

    for i in range(
        start,
        len(lines)
    ):

        line = lines[i].strip()

        for p in patterns:

            if re.search(
                p,
                line
            ):
                return i

    return None


def next_top_heading(
    lines,
    start
):

    for i in range(
        start + 1,
        len(lines)
    ):

        if re.match(
            r"^[一二三四五六七八九十百]+、",
            lines[i].strip()
        ):
            return i

    return len(lines)


def extract_top_section(
    lines,
    patterns
):

    idx = find_line(
        lines,
        patterns
    )

    if idx is None:
        return ""

    end = next_top_heading(
        lines,
        idx
    )

    return "\n".join(
        lines[idx + 1:end]
    ).strip()


# ============================================================
# 10. 提取主要业务
# ============================================================

def extract_business(lines):

    # 常规深交所/上交所格式
    normal_patterns = [

        r"^[一二三四五六七八九十百]+、"
        r"\s*报告期内公司从事的主要业务",

        r"^[一二三四五六七八九十百]+、"
        r"\s*报告期内公司从事的业务情况",

        r"^[一二三四五六七八九十百]+、"
        r"\s*公司从事的主要业务",

        r"^[一二三四五六七八九十百]+、"
        r"\s*主营业务",

        r"^[一二三四五六七八九十百]+、"
        r"\s*业务概要",
    ]

    idx = find_line(
        lines,
        normal_patterns
    )

    if idx is not None:

        end = next_top_heading(
            lines,
            idx
        )

        return "\n".join(
            lines[idx + 1:end]
        ).strip()

    # --------------------------------------------------------
    # 科创板：
    # 一、报告期内公司所从事的主要业务、经营模式、行业情况说明
    # --------------------------------------------------------

    idx = find_line(
        lines,
        [
            r"^[一二三四五六七八九十百]+、.*"
            r"主要业务.*经营模式.*行业情况"
        ]
    )

    if idx is None:
        return ""

    end = next_top_heading(
        lines,
        idx
    )

    industry_idx = find_line(
        lines,
        [
            r"^[（(][三四五六][）)].*所处行业",
            r"^[（(][三四五六][）)].*行业情况",
        ],
        start=idx + 1
    )

    if (
        industry_idx is not None
        and industry_idx < end
    ):

        return "\n".join(
            lines[
                idx + 1:
                industry_idx
            ]
        ).strip()

    return "\n".join(
        lines[idx + 1:end]
    ).strip()


# ============================================================
# 11. 提取行业情况
# ============================================================

def extract_industry(lines):

    normal_patterns = [

        r"^[一二三四五六七八九十百]+、"
        r"\s*报告期内公司所处行业情况",

        r"^[一二三四五六七八九十百]+、"
        r"\s*公司所处行业情况",

        r"^[一二三四五六七八九十百]+、"
        r"\s*行业情况",
    ]

    idx = find_line(
        lines,
        normal_patterns
    )

    if idx is not None:

        end = next_top_heading(
            lines,
            idx
        )

        return "\n".join(
            lines[idx + 1:end]
        ).strip()

    # 科创板合并章节
    combined_idx = find_line(
        lines,
        [
            r"^[一二三四五六七八九十百]+、.*"
            r"主要业务.*经营模式.*行业情况"
        ]
    )

    if combined_idx is None:
        return ""

    combined_end = next_top_heading(
        lines,
        combined_idx
    )

    industry_idx = find_line(
        lines,
        [
            r"^[（(][三四五六][）)].*所处行业",
            r"^[（(][三四五六][）)].*行业情况",
        ],
        start=combined_idx + 1
    )

    if (
        industry_idx is not None
        and industry_idx < combined_end
    ):

        return "\n".join(
            lines[
                industry_idx + 1:
                combined_end
            ]
        ).strip()

    return ""


# ============================================================
# 12. 提取核心竞争力
# ============================================================

def extract_core(lines):

    patterns = [

        r"^[一二三四五六七八九十百]+、"
        r"\s*报告期内核心竞争力分析",

        r"^[一二三四五六七八九十百]+、"
        r"\s*核心竞争力分析",

        r"^[一二三四五六七八九十百]+、"
        r".*核心竞争力"
    ]

    return extract_top_section(
        lines,
        patterns
    )


# ============================================================
# 13. 提取经营讨论/业务概述
# ============================================================

def extract_operation_summary(lines):

    # --------------------------------------------------------
    # 上交所/科创板：
    # 二/三、经营情况讨论与分析
    # --------------------------------------------------------

    idx = find_line(
        lines,
        [
            r"^[一二三四五六七八九十百]+、"
            r"\s*经营情况讨论与分析"
        ]
    )

    if idx is not None:

        end = next_top_heading(
            lines,
            idx
        )

        return "\n".join(
            lines[idx + 1:end]
        ).strip()

    # --------------------------------------------------------
    # 深交所：
    # 四、主营业务分析
    # --------------------------------------------------------

    idx = find_line(
        lines,
        [
            r"^[一二三四五六七八九十百]+、"
            r"\s*主营业务分析"
        ]
    )

    if idx is None:
        return ""

    top_end = next_top_heading(
        lines,
        idx
    )

    # 找概述
    overview_idx = find_line(
        lines,
        [
            r"^\d+\s*[、.．]\s*概述",
            r"^[（(]一[）)]\s*概述"
        ],
        start=idx + 1
    )

    # 找收入与成本
    income_idx = find_line(
        lines,
        [
            r"^\d+\s*[、.．]\s*收入与成本",
            r"^[（(][一二三四五六七八九十百]+[）)]"
            r"\s*收入与成本"
        ],
        start=idx + 1
    )

    start = (
        overview_idx + 1
        if (
            overview_idx is not None
            and overview_idx < top_end
        )
        else idx + 1
    )

    end = (
        income_idx
        if (
            income_idx is not None
            and income_idx < top_end
        )
        else top_end
    )

    if start >= end:
        return ""

    return "\n".join(
        lines[start:end]
    ).strip()


# ============================================================
# 14. 提取研发投入
# ============================================================

def extract_research(lines):

    research_patterns = [

        # 4、研发投入
        r"^\d+\s*[、.．]\s*研发投入\s*$",

        # 3、研发投入情况表
        r"^\d+\s*[、.．]\s*研发投入情况表",

        # （四）研发投入
        r"^[（(][一二三四五六七八九十百]+[）)]"
        r"\s*研发投入\s*$",

        r"^[（(][一二三四五六七八九十百]+[）)]"
        r"\s*研发投入情况",
    ]

    idx = find_line(
        lines,
        research_patterns
    )

    if idx is None:
        return ""

    heading = lines[idx].strip()

    # --------------------------------------------------------
    # 根据标题层级决定结束位置
    # --------------------------------------------------------

    if re.match(
        r"^\d+\s*[、.．]",
        heading
    ):

        sibling_pattern = (
            r"^\d+\s*[、.．]"
        )

    elif re.match(
        r"^[（(][一二三四五六七八九十百]+[）)]",
        heading
    ):

        sibling_pattern = (
            r"^[（(][一二三四五六七八九十百]+[）)]"
        )

    else:

        sibling_pattern = (
            r"^[一二三四五六七八九十百]+、"
        )

    end = len(lines)

    for i in range(
        idx + 1,
        len(lines)
    ):

        line = lines[i].strip()

        # 下一个同层级标题
        if re.match(
            sibling_pattern,
            line
        ):
            end = i
            break

        # 新一级章节
        if re.match(
            r"^[一二三四五六七八九十百]+、",
            line
        ):
            end = i
            break

    return "\n".join(
        lines[idx + 1:end]
    ).strip()


# ============================================================
# 15. PDF第三节 -> Embedding标准化文本
# ============================================================

def standardize_third_section(
    third_section
):

    cleaned = basic_clean(
        third_section
    )

    cleaned = repair_linebreaks(
        cleaned
    )

    lines = [
        x.strip()
        for x in cleaned.splitlines()
        if x.strip()
    ]

    business = extract_business(
        lines
    )

    industry = extract_industry(
        lines
    )

    core = extract_core(
        lines
    )

    operation = extract_operation_summary(
        lines
    )

    research = extract_research(
        lines
    )

    parts = []

    if business:

        parts.append(
            "【主要业务】\n"
            + business
        )

    if industry:

        parts.append(
            "【行业情况】\n"
            + industry
        )

    if core:

        parts.append(
            "【核心竞争力】\n"
            + core
        )

    if operation:

        parts.append(
            "【经营情况讨论与业务概述】\n"
            + operation
        )

    if research:

        parts.append(
            "【研发投入】\n"
            + research
        )

    final_text = "\n\n".join(
        parts
    )

    key_count = sum([
        bool(business),
        bool(core),
        bool(research)
    ])

    if not final_text:

        status = "失败"

    elif key_count == 3:

        status = "通过"

    else:

        status = "需复核"

    return {
        "text": final_text,
        "business": business,
        "industry": industry,
        "core": core,
        "operation": operation,
        "research": research,
        "status": status,
    }


# ============================================================
# 16. 找Embedding目录里的旧TXT
# ============================================================

def find_existing_txt(
    ticker,
    company
):

    txt_files = list(
        EMBEDDING_DIR.glob(
            "*.txt"
        )
    )

    # 优先代码
    if ticker:

        for txt in txt_files:

            if ticker.lower() in txt.name.lower():
                return txt

        code = ticker[:6]

        for txt in txt_files:

            if code in txt.name:
                return txt

    # 再按公司名
    normalized_company = (
        company
        .replace(" ", "")
        .replace("*", "")
    )

    for txt in txt_files:

        n = (
            txt.name
            .replace(" ", "")
            .replace("*", "")
        )

        if (
            normalized_company
            and normalized_company in n
        ):
            return txt

    return None


# ============================================================
# 17. 读取V2 Excel
# ============================================================

df = pd.read_excel(
    OLD_EXCEL
)

print("\n" + "=" * 80)
print("原始Excel读取完成")
print("=" * 80)

print(
    f"总公司数：{len(df)}"
)


# ============================================================
# 18. 自动判断哪些公司需要PDF重提取
# ============================================================

if "质量状态" in df.columns:

    problem_mask = (
        df["质量状态"]
        .astype(str)
        .str.strip()
        .ne("通过")
    )

else:

    # 如果没有质量状态列，则按照三个关键字段判断
    problem_mask = (
        df["主要业务"].astype(str).ne("是")
        |
        df["核心竞争力"].astype(str).ne("是")
        |
        df["研发投入"].astype(str).ne("是")
    )


problem_df = df[
    problem_mask
].copy()


print(
    f"需要重新从PDF提取的公司数："
    f"{len(problem_df)}"
)

if len(problem_df) == 0:

    print(
        "\n没有发现需修复公司。"
    )

    # 即使没有异常，也生成最终命名文件
    df.to_excel(
        NEW_EXCEL,
        index=False
    )

    print(
        f"\n最终Excel已输出：\n"
        f"{NEW_EXCEL}"
    )

    raise SystemExit


print("\n需修复公司：")

for _, row in problem_df.iterrows():

    print(
        " -",
        row["公司文件名"]
    )


# ============================================================
# 19. 逐公司修复
# ============================================================

success_count = 0
fail_count = 0

for index, row in problem_df.iterrows():

    original_name = str(
        row["公司文件名"]
    )

    ticker, company = parse_company_info(
        original_name
    )

    print(
        "\n"
        + "=" * 100
    )

    print(
        f"处理：{company}"
    )

    print(
        f"股票代码：{ticker}"
    )

    print(
        "=" * 100
    )

    # --------------------------------------------------------
    # 找PDF
    # --------------------------------------------------------

    pdf_path = find_pdf(
        ticker,
        company
    )

    if pdf_path is None:

        print(
            f"❌ 未找到PDF：{company}"
        )

        fail_count += 1
        continue

    print(
        f"PDF：{pdf_path.name}"
    )

    try:

        # ----------------------------------------------------
        # PDF -> 全文
        # ----------------------------------------------------

        pdf_text = pdf_to_text(
            pdf_path
        )

        print(
            f"PDF文本字符数："
            f"{len(pdf_text)}"
        )

        # ----------------------------------------------------
        # 截第三节
        # ----------------------------------------------------

        third_section = extract_third_section(
            pdf_text
        )

        print(
            f"第三节原始字符数："
            f"{len(third_section)}"
        )

        # ----------------------------------------------------
        # 标准化
        # ----------------------------------------------------

        result = standardize_third_section(
            third_section
        )

        final_text = result[
            "text"
        ]

        print(
            f"标准化字符数："
            f"{len(final_text)}"
        )

        print(
            "\n章节检测："
        )

        print(
            "主要业务：",
            "√"
            if result["business"]
            else "×"
        )

        print(
            "行业情况：",
            "√"
            if result["industry"]
            else "×"
        )

        print(
            "核心竞争力：",
            "√"
            if result["core"]
            else "×"
        )

        print(
            "经营情况讨论/业务概述：",
            "√"
            if result["operation"]
            else "×"
        )

        print(
            "研发投入：",
            "√"
            if result["research"]
            else "×"
        )

        print(
            "质量状态：",
            result["status"]
        )

        # ----------------------------------------------------
        # 如果连主要业务都没提出来，不覆盖原TXT
        # ----------------------------------------------------

        if not final_text:

            print(
                "❌ 标准化结果为空，"
                "为避免误覆盖，跳过。"
            )

            fail_count += 1
            continue

        # ----------------------------------------------------
        # 找旧TXT
        # ----------------------------------------------------

        old_txt = find_existing_txt(
            ticker,
            company
        )

        if old_txt:

            output_txt = old_txt

            if MAKE_BACKUP:

                backup_file = (
                    BACKUP_DIR
                    / old_txt.name
                )

                shutil.copy2(
                    old_txt,
                    backup_file
                )

        else:

            # 没找到旧文件时，新建
            safe_ticker = (
                ticker
                if ticker
                else "UNKNOWN"
            )

            output_txt = (
                EMBEDDING_DIR
                / (
                    f"{safe_ticker}-"
                    f"{company}-"
                    f"2025年年度报告.txt"
                )
            )

        # ----------------------------------------------------
        # 覆盖TXT
        # ----------------------------------------------------

        output_txt.write_text(
            final_text,
            encoding="utf-8"
        )

        print(
            f"\n✅ TXT已替换："
            f"\n{output_txt}"
        )

        # ----------------------------------------------------
        # 更新Excel这一行
        # ----------------------------------------------------

        original_len = len(
            third_section
        )

        standard_len = len(
            final_text
        )

        ratio = (
            standard_len
            / original_len
            if original_len
            else 0
        )

        # 基础字段
        df.at[
            index,
            "原始字符数"
        ] = original_len

        df.at[
            index,
            "标准化字符数"
        ] = standard_len

        df.at[
            index,
            "保留比例"
        ] = round(
            ratio,
            4
        )

        df.at[
            index,
            "主要业务"
        ] = (
            "是"
            if result["business"]
            else "否"
        )

        df.at[
            index,
            "行业情况"
        ] = (
            "是"
            if result["industry"]
            else "否"
        )

        df.at[
            index,
            "核心竞争力"
        ] = (
            "是"
            if result["core"]
            else "否"
        )

        # 兼容两版列名
        if (
            "经营情况讨论与业务概述"
            in df.columns
        ):

            df.at[
                index,
                "经营情况讨论与业务概述"
            ] = (
                "是"
                if result["operation"]
                else "否"
            )

        if (
            "主营业务概述"
            in df.columns
        ):

            df.at[
                index,
                "主营业务概述"
            ] = (
                "是"
                if result["operation"]
                else "否"
            )

        df.at[
            index,
            "研发投入"
        ] = (
            "是"
            if result["research"]
            else "否"
        )

        if "质量状态" not in df.columns:

            df["质量状态"] = ""

        df.at[
            index,
            "质量状态"
        ] = result["status"]

        if "最终文本" not in df.columns:

            df["最终文本"] = ""

        df.at[
            index,
            "最终文本"
        ] = final_text

        success_count += 1

    except Exception as e:

        print(
            f"\n❌ {company} 处理失败："
            f"{e}"
        )

        fail_count += 1


# ============================================================
# 20. 输出最终Excel
# ============================================================

df.to_excel(
    NEW_EXCEL,
    index=False
)


# ============================================================
# 21. 最终检查
# ============================================================

if "质量状态" in df.columns:

    status_count = (
        df["质量状态"]
        .fillna("")
        .value_counts()
    )

else:

    status_count = None


print(
    "\n"
    + "=" * 100
)

print(
    "全部处理完成"
)

print(
    "=" * 100
)

print(
    f"\n本次成功修复："
    f"{success_count} 家"
)

print(
    f"本次处理失败："
    f"{fail_count} 家"
)

print(
    f"\nEmbedding标准化TXT目录："
    f"\n{EMBEDDING_DIR}"
)

print(
    f"\n最终Excel："
    f"\n{NEW_EXCEL}"
)

if status_count is not None:

    print(
        "\n最终质量状态统计："
    )

    print(
        status_count
    )


# ============================================================
# 22. 再列出仍需复核的公司
# ============================================================

if (
    "质量状态"
    in df.columns
):

    remaining = df[
        df["质量状态"]
        .astype(str)
        .str.strip()
        .ne("通过")
    ]

    if len(remaining) == 0:

        print(
            "\n✅ 所有公司均已通过关键字段检查。"
        )

    else:

        print(
            "\n⚠ 仍需复核的公司："
        )

        for _, row in remaining.iterrows():

            print(
                " -",
                row["公司文件名"],
                "|",
                row["质量状态"]
            )