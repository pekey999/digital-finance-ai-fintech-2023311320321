from pathlib import Path
import os
import re
import json
import math
import time
import pickle
import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from openai import OpenAI
from tqdm import tqdm


# ============================================================
# 0. 基础路径
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = REPO_ROOT

TXT_DIR = BASE_DIR / "data" / "part2_business_layout" / "embedding_texts"

OUTPUT_DIR = BASE_DIR / "outputs" / "part2_business_layout"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CACHE_DIR = BASE_DIR / ".cache" / "embedding"

CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 1. 词库JSON
#
# 推荐先设为 None：
# 程序会自动寻找“4类、总词数>=100”的JSON。
#
# 如果自动寻找失败，再手动写完整路径，例如：
#
# LEXICON_JSON = Path(
# )
# ============================================================

LEXICON_JSON = BASE_DIR / "data" / "part2_business_layout" / "最终词库.json"


# ============================================================
# 2. 百炼配置
# ============================================================
# ============================================================
# 百炼 API 配置
# GitHub提交版只从环境变量读取，不在代码中保存真实密钥
# ============================================================

API_KEY = os.getenv("DASHSCOPE_API_KEY", "")

BASE_URL = os.getenv(
    "DASHSCOPE_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
)

MODEL_NAME = os.getenv("DASHSCOPE_EMBEDDING_MODEL", "text-embedding-v4")
EMBEDDING_DIM = 1024
BATCH_SIZE = 10


API_KEY = API_KEY.strip()

if (
    not API_KEY
    or "这里粘贴" in API_KEY
):
    raise ValueError(
        "未检测到 DASHSCOPE_API_KEY。请先设置环境变量后再运行。"
    )


client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=60.0
)


# ============================================================
# 3. 文本分段参数
# ============================================================

# 这里用“中文字符数”而不是Token数控制。
# 500字符远小于模型限制，比较稳。
CHUNK_SIZE = 500

# 相邻文本块保留一定上下文
CHUNK_OVERLAP = 80

# 公司某一技术类别最终得分：
# 取该类别相似度最高的前20%文本块平均值
TOP_RATIO = 0.20


# ============================================================
# 4. 输出路径
# ============================================================

OUTPUT_EXCEL = (
    OUTPUT_DIR
    / "预训练Embedding语义分析结果.xlsx"
)

OUTPUT_HEATMAP = (
    OUTPUT_DIR
    / "图2-Embedding四类语义得分热力图.png"
)

CACHE_FILE = (
    CACHE_DIR
    / "text_embedding_v4_1024.pkl"
)


# ============================================================
# 5. 向量标准化
# ============================================================

def l2_normalize(vectors):

    arr = np.asarray(
        vectors,
        dtype=np.float32
    )

    if arr.ndim == 1:
        arr = arr.reshape(
            1,
            -1
        )

    norms = np.linalg.norm(
        arr,
        axis=1,
        keepdims=True
    )

    norms[
        norms == 0
    ] = 1.0

    return (
        arr / norms
    )


# ============================================================
# 6. 读取/保存Embedding缓存
# ============================================================

if CACHE_FILE.exists():

    try:

        with open(
            CACHE_FILE,
            "rb"
        ) as f:

            embedding_cache = pickle.load(
                f
            )

        print(
            f"已加载Embedding缓存："
            f"{len(embedding_cache)} 条"
        )

    except Exception:

        embedding_cache = {}

else:

    embedding_cache = {}


def save_cache():

    with open(
        CACHE_FILE,
        "wb"
    ) as f:

        pickle.dump(
            embedding_cache,
            f
        )


# ============================================================
# 7. 文本Hash
# ============================================================

def text_hash(text):

    key = (
        MODEL_NAME
        + "|"
        + str(EMBEDDING_DIM)
        + "|"
        + text
    )

    return hashlib.sha256(
        key.encode(
            "utf-8"
        )
    ).hexdigest()


# ============================================================
# 8. 正式调用Embedding
# ============================================================

def embed_texts(
    texts,
    description="Embedding"
):

    if not texts:
        return np.empty(
            (0, EMBEDDING_DIM),
            dtype=np.float32
        )

    vectors = [
        None
        for _ in texts
    ]

    missing_indices = []

    missing_texts = []

    # --------------------------------------------------------
    # 先查本地缓存
    # --------------------------------------------------------

    for i, text in enumerate(texts):

        key = text_hash(
            text
        )

        if key in embedding_cache:

            vectors[i] = (
                embedding_cache[key]
            )

        else:

            missing_indices.append(
                i
            )

            missing_texts.append(
                text
            )

    print(
        f"\n{description}"
    )

    print(
        f"总文本数：{len(texts)}"
    )

    print(
        f"缓存命中："
        f"{len(texts) - len(missing_texts)}"
    )

    print(
        f"需要API调用："
        f"{len(missing_texts)}"
    )

    # --------------------------------------------------------
    # API调用
    # --------------------------------------------------------

    for start in tqdm(
        range(
            0,
            len(missing_texts),
            BATCH_SIZE
        ),
        desc=description
    ):

        batch_texts = (
            missing_texts[
                start:
                start + BATCH_SIZE
            ]
        )

        batch_indices = (
            missing_indices[
                start:
                start + BATCH_SIZE
            ]
        )

        success = False

        last_error = None

        # 最多尝试5次
        for attempt in range(
            1,
            6
        ):

            try:

                response = (
                    client.embeddings.create(
                        model=MODEL_NAME,
                        input=batch_texts,
                        dimensions=EMBEDDING_DIM,
                        encoding_format="float"
                    )
                )

                response_data = sorted(
                    response.data,
                    key=lambda x: x.index
                )

                if len(
                    response_data
                ) != len(
                    batch_texts
                ):

                    raise RuntimeError(
                        "API返回向量数量与输入数量不一致。"
                    )

                for local_i, item in enumerate(
                    response_data
                ):

                    original_i = (
                        batch_indices[
                            local_i
                        ]
                    )

                    vector = (
                        item.embedding
                    )

                    vectors[
                        original_i
                    ] = vector

                    key = text_hash(
                        batch_texts[
                            local_i
                        ]
                    )

                    embedding_cache[
                        key
                    ] = vector

                success = True

                # 每批成功立即保存缓存
                save_cache()

                break

            except Exception as e:

                last_error = e

                error_text = str(e)

                # ========================================================
                # 401认证错误：直接停止
                # 重试没有意义
                # ========================================================

                if (
                        "401" in error_text
                        or "invalid_api_key" in error_text.lower()
                        or "invalid api-key" in error_text.lower()
                ):
                    raise RuntimeError(
                        "\n百炼API认证失败：401 invalid_api_key。\n\n"
                        "请检查代码顶部：\n"
                        "API_KEY 是否与02测试成功时完全相同；\n"
                        "BASE_URL 是否与02测试成功时完全相同。\n"
                    ) from e

                # ========================================================
                # 403
                # ========================================================

                if "403" in error_text:
                    raise RuntimeError(
                        "\n百炼API返回403，"
                        "当前Key没有模型访问权限。"
                    ) from e

                # ========================================================
                # 404
                # ========================================================

                if "404" in error_text:
                    raise RuntimeError(
                        "\n百炼API返回404，"
                        "请检查BASE_URL或模型名称。"
                    ) from e

                # ========================================================
                # 网络、限流等临时错误才重试
                # ========================================================

                wait_seconds = 2 ** attempt

                print(
                    f"\n第{attempt}次调用失败："
                    f"{e}"
                )

                if attempt < 5:
                    print(
                        f"{wait_seconds}秒后重试..."
                    )

                    time.sleep(
                        wait_seconds
                    )

        if not success:

            raise RuntimeError(
                "Embedding调用连续失败5次。\n"
                f"最后错误：{last_error}"
            )

    arr = np.asarray(
        vectors,
        dtype=np.float32
    )

    return arr


# ============================================================
# 9. 关键词清洗
# ============================================================

KEYWORD_FIELDS = {
    "keyword",
    "keywords",
    "term",
    "terms",
    "name",
    "关键词",
    "词",
    "词语",
    "术语",
    "中文关键词",
    "英文关键词",
    "中文",
    "english",
    "chinese",
}


def clean_keyword(text):

    if not isinstance(
        text,
        str
    ):
        return None

    text = text.strip()

    # 去掉可能的编号
    text = re.sub(
        r"^[\d一二三四五六七八九十"
        r"①②③④⑤⑥⑦⑧⑨⑩"
        r"、.．()\s]+",
        "",
        text
    )

    text = text.strip(
        " ：:;,，；。"
    )

    # 太短或太长都不当关键词
    if not (
        1 <= len(text) <= 60
    ):
        return None

    return text


def extract_keywords_from_object(obj):

    result = []

    if isinstance(
        obj,
        str
    ):

        keyword = clean_keyword(
            obj
        )

        if keyword:
            result.append(
                keyword
            )

    elif isinstance(
        obj,
        list
    ):

        for item in obj:

            if isinstance(
                item,
                str
            ):

                keyword = clean_keyword(
                    item
                )

                if keyword:
                    result.append(
                        keyword
                    )

            elif isinstance(
                item,
                dict
            ):

                matched_field = False

                for key, value in item.items():

                    if (
                        str(key).lower()
                        in KEYWORD_FIELDS
                    ):

                        matched_field = True

                        result.extend(
                            extract_keywords_from_object(
                                value
                            )
                        )

                # 如果不存在明显关键词字段，
                # 再尝试向下递归
                if not matched_field:

                    for value in item.values():

                        if isinstance(
                            value,
                            (list, dict)
                        ):

                            result.extend(
                                extract_keywords_from_object(
                                    value
                                )
                            )

    elif isinstance(
        obj,
        dict
    ):

        matched_field = False

        for key, value in obj.items():

            if (
                str(key).lower()
                in KEYWORD_FIELDS
            ):

                matched_field = True

                result.extend(
                    extract_keywords_from_object(
                        value
                    )
                )

        if not matched_field:

            for value in obj.values():

                if isinstance(
                    value,
                    (list, dict)
                ):

                    result.extend(
                        extract_keywords_from_object(
                            value
                        )
                    )

    return result


# ============================================================
# 10. 在JSON中寻找“四类词库”
# ============================================================

def search_category_mapping(
    obj,
    path="root"
):

    candidates = []

    if isinstance(
        obj,
        dict
    ):

        category_map = {}

        for key, value in obj.items():

            words = (
                extract_keywords_from_object(
                    value
                )
            )

            # 去重
            unique_words = list(
                dict.fromkeys(
                    words
                )
            )

            # 每类至少10个词才认为可能是类别
            if len(
                unique_words
            ) >= 10:

                category_map[
                    str(key)
                ] = unique_words

        # 我们的正式词库就是4类
        if (
            len(category_map) == 4
            and
            sum(
                len(v)
                for v in category_map.values()
            ) >= 100
        ):

            candidates.append(
                (
                    path,
                    category_map
                )
            )

        # 向下搜索
        for key, value in obj.items():

            if isinstance(
                value,
                (dict, list)
            ):

                candidates.extend(
                    search_category_mapping(
                        value,
                        path=f"{path}.{key}"
                    )
                )

    elif isinstance(
        obj,
        list
    ):

        for i, value in enumerate(
            obj
        ):

            if isinstance(
                value,
                (dict, list)
            ):

                candidates.extend(
                    search_category_mapping(
                        value,
                        path=f"{path}[{i}]"
                    )
                )

    return candidates


# ============================================================
# 11. 自动寻找词库JSON
# ============================================================
# ============================================================
# 自动寻找正式347词四分类词库
# ============================================================

# ============================================================
# 正式读取347词最终词库
# 对应：
# 1.最终词库.json
#
# JSON结构：
# {
#   "categories": [
#       {
#           "category": "核心技术",
#           "count": 86,
#           "keywords": [
#               {"cn": "...", "en": "..."}
#           ]
#       }
#   ]
# }
# ============================================================

def load_lexicon():

    if LEXICON_JSON is None:

        raise RuntimeError(
            "LEXICON_JSON 尚未指定。"
        )

    lexicon_file = Path(
        LEXICON_JSON
    )

    if not lexicon_file.exists():

        raise FileNotFoundError(
            f"找不到正式词库：\n"
            f"{lexicon_file}"
        )

    # --------------------------------------------------------
    # 读取JSON
    # --------------------------------------------------------

    with open(
        lexicon_file,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    # --------------------------------------------------------
    # 检查最外层结构
    # --------------------------------------------------------

    if "categories" not in data:

        raise RuntimeError(
            "最终词库JSON中没有 categories 字段。"
        )

    categories = data[
        "categories"
    ]

    if not isinstance(
        categories,
        list
    ):

        raise RuntimeError(
            "categories 字段不是列表。"
        )

    # --------------------------------------------------------
    # 正式类别及目标数量
    # --------------------------------------------------------

    EXPECTED_COUNTS = {

        "核心技术": 86,

        "技术工具与基础设施": 82,

        "金融应用场景": 97,

        "安全与合规": 82
    }

    lexicon = {}

    detail_records = []

    # --------------------------------------------------------
    # 逐类别读取
    # --------------------------------------------------------

    for item in categories:

        category = str(
            item.get(
                "category",
                ""
            )
        ).strip()

        declared_count = item.get(
            "count",
            None
        )

        keyword_items = item.get(
            "keywords",
            []
        )

        if not category:

            raise RuntimeError(
                "发现没有category名称的类别。"
            )

        if category not in EXPECTED_COUNTS:

            raise RuntimeError(
                f"发现未知类别：{category}"
            )

        keyword_texts = []

        for keyword_item in keyword_items:

            # --------------------------------------------
            # 正式JSON应该是：
            # {"cn": "...", "en": "..."}
            # --------------------------------------------

            if isinstance(
                keyword_item,
                dict
            ):

                cn = str(
                    keyword_item.get(
                        "cn",
                        ""
                    )
                ).strip()

                en = str(
                    keyword_item.get(
                        "en",
                        ""
                    )
                ).strip()

            elif isinstance(
                keyword_item,
                str
            ):

                cn = (
                    keyword_item.strip()
                )

                en = ""

            else:

                continue

            if not cn and not en:
                continue

            # --------------------------------------------
            # Embedding输入使用中英文联合表示
            #
            # 例如：
            # 人工智能（Artificial Intelligence）
            #
            # 保留347条正式词库口径，
            # 不在这里进行第二次去重。
            # --------------------------------------------

            if (
                cn
                and en
                and cn.lower()
                != en.lower()
            ):

                embedding_keyword = (
                    f"{cn}（{en}）"
                )

            else:

                embedding_keyword = (
                    cn or en
                )

            keyword_texts.append(
                embedding_keyword
            )

            detail_records.append(
                {
                    "类别":
                        category,

                    "中文关键词":
                        cn,

                    "英文关键词":
                        en,

                    "Embedding输入":
                        embedding_keyword
                }
            )

        # --------------------------------------------
        # 数量检查
        # --------------------------------------------

        actual_count = len(
            keyword_texts
        )

        expected_count = (
            EXPECTED_COUNTS[
                category
            ]
        )

        if actual_count != expected_count:

            raise RuntimeError(
                f"\n{category} 数量异常：\n"
                f"JSON实际读取：{actual_count}\n"
                f"预期数量：{expected_count}"
            )

        if (
            declared_count is not None
            and int(
                declared_count
            ) != actual_count
        ):

            raise RuntimeError(
                f"\n{category} 的count字段"
                f"与keywords实际数量不一致：\n"
                f"count={declared_count}\n"
                f"实际={actual_count}"
            )

        lexicon[
            category
        ] = keyword_texts

    # --------------------------------------------------------
    # 四分类检查
    # --------------------------------------------------------

    if set(
        lexicon.keys()
    ) != set(
        EXPECTED_COUNTS.keys()
    ):

        raise RuntimeError(
            "正式词库四个类别不完整。"
        )

    # --------------------------------------------------------
    # 总词数检查
    # --------------------------------------------------------

    total = sum(
        len(words)
        for words in lexicon.values()
    )

    if total != 347:

        raise RuntimeError(
            f"正式词库总词数为 {total}，"
            "不是347。"
        )

    # --------------------------------------------------------
    # 控制台显示
    # --------------------------------------------------------

    print(
        "\n"
        + "=" * 80
    )

    print(
        "✅ 正式347词词库读取成功"
    )

    print(
        "=" * 80
    )

    print(
        f"文件：{lexicon_file}"
    )

    for category, words in (
        lexicon.items()
    ):

        print(
            f"{category}: "
            f"{len(words)} 个"
        )

    print(
        f"总词数：{total}"
    )

    print(
        "✅ 4分类 + 347词检查通过"
    )

    return (
        lexicon_file,
        lexicon
    )

# ============================================================
# 12. 标准化公司名称
# ============================================================

def parse_company(
    file_path
):

    stem = file_path.stem

    ticker_match = re.search(
        r"(\d{6}\.(?:SZ|SH))",
        stem,
        flags=re.I
    )

    ticker = (
        ticker_match
        .group(1)
        .upper()
        if ticker_match
        else ""
    )

    company = ""

    if ticker:

        m = re.search(
            re.escape(
                ticker
            )
            + r"\s*-\s*(.+?)"
            + r"(?:-\s*20\d{2}年年度报告|$)",
            stem,
            flags=re.I
        )

        if m:

            company = (
                m.group(1)
                .strip()
            )

    if not company:

        temp = re.sub(
            r"^提取自(?:20\d{2}-\d{2}-\d{2}-)?",
            "",
            stem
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

        company = (
            temp.strip()
        )

    return (
        ticker,
        company
    )


# ============================================================
# 13. 按标准化章节拆分
# ============================================================

def split_sections(
    text
):

    pattern = (
        r"【([^】]+)】"
    )

    matches = list(
        re.finditer(
            pattern,
            text
        )
    )

    # 如果没有章节标记
    if not matches:

        return [
            (
                "全文",
                text.strip()
            )
        ]

    sections = []

    for i, match in enumerate(
        matches
    ):

        section_name = (
            match.group(1)
            .strip()
        )

        start = match.end()

        if i + 1 < len(
            matches
        ):

            end = (
                matches[
                    i + 1
                ].start()
            )

        else:

            end = len(
                text
            )

        content = (
            text[
                start:end
            ]
            .strip()
        )

        if content:

            sections.append(
                (
                    section_name,
                    content
                )
            )

    return sections


# ============================================================
# 14. 句子切分
# ============================================================

def sentence_split(
    text
):

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    if not text:
        return []

    # 保留中文句末标点
    sentences = re.split(
        r"(?<=[。！？；!?;])",
        text
    )

    return [
        s.strip()
        for s in sentences
        if s.strip()
    ]


# ============================================================
# 15. 分段
# ============================================================

def chunk_section(
    section_name,
    content
):

    sentences = sentence_split(
        content
    )

    chunks = []

    current = ""

    for sentence in sentences:

        # 单个句子特别长
        if len(
            sentence
        ) > CHUNK_SIZE:

            # 先保存之前内容
            if current:

                chunks.append(
                    current.strip()
                )

                current = ""

            # 长句固定窗口拆分
            step = (
                CHUNK_SIZE
                - CHUNK_OVERLAP
            )

            for start in range(
                0,
                len(sentence),
                step
            ):

                part = sentence[
                    start:
                    start + CHUNK_SIZE
                ]

                if part.strip():

                    chunks.append(
                        part.strip()
                    )

            continue

        # 正常累计
        if (
            len(current)
            + len(sentence)
            <= CHUNK_SIZE
        ):

            current += sentence

        else:

            if current:

                chunks.append(
                    current.strip()
                )

                overlap_text = (
                    current[
                        -CHUNK_OVERLAP:
                    ]
                )

            else:

                overlap_text = ""

            current = (
                overlap_text
                + sentence
            )

    if current.strip():

        chunks.append(
            current.strip()
        )

    # Embedding输入增加章节信息
    result = []

    for chunk in chunks:

        embedding_text = (
            f"{section_name}："
            f"{chunk}"
        )

        result.append(
            (
                section_name,
                chunk,
                embedding_text
            )
        )

    return result


# ============================================================
# 16. 一家公司生成全部文本块
# ============================================================

def make_company_chunks(
    file_path
):

    text = file_path.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    sections = split_sections(
        text
    )

    chunks = []

    chunk_id = 1

    for (
        section_name,
        content
    ) in sections:

        section_chunks = (
            chunk_section(
                section_name,
                content
            )
        )

        for (
            sec,
            raw_chunk,
            embedding_text
        ) in section_chunks:

            chunks.append(
                {
                    "chunk_id":
                        chunk_id,

                    "section":
                        sec,

                    "text":
                        raw_chunk,

                    "embedding_text":
                        embedding_text,

                    "chars":
                        len(
                            raw_chunk
                        )
                }
            )

            chunk_id += 1

    return chunks


# ============================================================
# 17. 加载词库
# ============================================================

lexicon_file, lexicon = (
    load_lexicon()
)

category_names = list(
    lexicon.keys()
)


# ============================================================
# 18. 关键词Embedding
# ============================================================

print(
    "\n"
    + "=" * 80
)

print(
    "第一阶段：构建四类关键词语义中心"
)

print(
    "=" * 80
)


category_centroids = {}

lexicon_records = []


for category in category_names:

    keywords = (
        lexicon[
            category
        ]
    )

    print(
        f"\n类别：{category}"
    )

    print(
        f"关键词数：{len(keywords)}"
    )

    # --------------------------------------------
    # 关键词本身Embedding
    # --------------------------------------------

    keyword_vectors = (
        embed_texts(
            keywords,
            description=(
                f"关键词-{category}"
            )
        )
    )

    # --------------------------------------------
    # 每个词向量先L2标准化
    # --------------------------------------------

    keyword_vectors_norm = (
        l2_normalize(
            keyword_vectors
        )
    )

    # --------------------------------------------
    # 类别中心 = 标准化词向量平均
    # --------------------------------------------

    centroid = np.mean(
        keyword_vectors_norm,
        axis=0
    )

    # 中心再次标准化
    centroid = (
        centroid
        / max(
            np.linalg.norm(
                centroid
            ),
            1e-12
        )
    )

    category_centroids[
        category
    ] = centroid

    for keyword in keywords:

        lexicon_records.append(
            {
                "类别":
                    category,

                "关键词":
                    keyword
            }
        )


# 4 × 1024
centroid_matrix = np.vstack(
    [
        category_centroids[
            category
        ]
        for category in category_names
    ]
)


# ============================================================
# 19. 加载51家公司标准化TXT
# ============================================================

txt_files = sorted(
    TXT_DIR.glob(
        "*.txt"
    )
)


if not txt_files:

    raise FileNotFoundError(
        f"没有找到标准化TXT：\n"
        f"{TXT_DIR}"
    )


print(
    "\n"
    + "=" * 80
)

print(
    "第二阶段：读取公司标准化文本"
)

print(
    "=" * 80
)

print(
    f"发现TXT文件："
    f"{len(txt_files)} 个"
)

if len(
    txt_files
) != 51:

    print(
        "⚠ 注意：当前TXT数量不是51。"
        "程序仍会继续运行，请之后检查。"
    )


# ============================================================
# 20. 先准备所有公司文本块
# ============================================================

all_chunk_records = []

company_chunk_map = {}


for file_path in txt_files:

    ticker, company = (
        parse_company(
            file_path
        )
    )

    chunks = (
        make_company_chunks(
            file_path
        )
    )

    company_key = (
        ticker
        if ticker
        else company
    )

    company_chunk_map[
        company_key
    ] = {
        "ticker":
            ticker,

        "company":
            company,

        "file":
            file_path.name,

        "chunks":
            chunks
    }

    for chunk in chunks:

        all_chunk_records.append(
            {
                "company_key":
                    company_key,

                "ticker":
                    ticker,

                "company":
                    company,

                **chunk
            }
        )


print(
    f"公司总数："
    f"{len(company_chunk_map)}"
)

print(
    f"文本块总数："
    f"{len(all_chunk_records)}"
)


# ============================================================
# 21. 所有文本块Embedding
# ============================================================

print(
    "\n"
    + "=" * 80
)

print(
    "第三阶段：公司年报文本分段Embedding"
)

print(
    "=" * 80
)


all_embedding_texts = [
    item[
        "embedding_text"
    ]
    for item in all_chunk_records
]


all_vectors = embed_texts(
    all_embedding_texts,
    description="公司文本块Embedding"
)


# 标准化后可以直接点积作为余弦相似度
all_vectors_norm = (
    l2_normalize(
        all_vectors
    )
)


# ============================================================
# 22. 文本块 × 四类中心 相似度
# ============================================================

similarity_matrix = (
    all_vectors_norm
    @ centroid_matrix.T
)


for i, record in enumerate(
    all_chunk_records
):

    for j, category in enumerate(
        category_names
    ):

        record[
            category
        ] = float(
            similarity_matrix[
                i,
                j
            ]
        )


# ============================================================
# 23. 公司层面汇总
# ============================================================

print(
    "\n"
    + "=" * 80
)

print(
    "第四阶段：计算公司级四类语义得分"
)

print(
    "=" * 80
)


company_results = []


for company_key, info in (
    company_chunk_map.items()
):

    company_records = [
        x
        for x in all_chunk_records
        if x[
            "company_key"
        ] == company_key
    ]

    n_chunks = len(
        company_records
    )

    if n_chunks == 0:
        continue

    result = {
        "股票代码":
            info[
                "ticker"
            ],

        "公司名称":
            info[
                "company"
            ],

        "文本块数量":
            n_chunks,
    }

    category_scores = {}

    # --------------------------------------------
    # 对每一个技术类别
    # 取Top 20%文本块相似度均值
    # --------------------------------------------

    for category in category_names:

        scores = np.array(
            [
                record[
                    category
                ]
                for record in company_records
            ],
            dtype=float
        )

        top_k = max(
            1,
            math.ceil(
                len(scores)
                * TOP_RATIO
            )
        )

        top_scores = np.sort(
            scores
        )[
            -top_k:
        ]

        company_score = float(
            np.mean(
                top_scores
            )
        )

        category_scores[
            category
        ] = company_score

        result[
            f"{category}_语义得分"
        ] = round(
            company_score,
            6
        )

    # --------------------------------------------
    # 排名
    # --------------------------------------------

    sorted_categories = sorted(
        category_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    core_category = (
        sorted_categories[
            0
        ][0]
    )

    second_category = (
        sorted_categories[
            1
        ][0]
    )

    first_score = (
        sorted_categories[
            0
        ][1]
    )

    second_score = (
        sorted_categories[
            1
        ][1]
    )

    result[
        "Embedding核心方向"
    ] = core_category

    result[
        "次高方向"
    ] = second_category

    # 注意：
    # 这里只是相似度领先差，不叫“概率”
    result[
        "核心方向领先差"
    ] = round(
        first_score
        - second_score,
        6
    )

    company_results.append(
        result
    )


company_df = pd.DataFrame(
    company_results
)


# ============================================================
# 24. 分段结果DataFrame
# ============================================================

chunk_output_records = []


for record in all_chunk_records:

    row = {
        "股票代码":
            record[
                "ticker"
            ],

        "公司名称":
            record[
                "company"
            ],

        "文本块序号":
            record[
                "chunk_id"
            ],

        "所属章节":
            record[
                "section"
            ],

        "字符数":
            record[
                "chars"
            ],

        "文本":
            record[
                "text"
            ]
    }

    # 四类分数
    scores = {}

    for category in category_names:

        score = record[
            category
        ]

        row[
            f"{category}_相似度"
        ] = round(
            score,
            6
        )

        scores[
            category
        ] = score

    sorted_chunk = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    row[
        "该文本块最高语义类别"
    ] = (
        sorted_chunk[
            0
        ][0]
    )

    chunk_output_records.append(
        row
    )


chunk_df = pd.DataFrame(
    chunk_output_records
)


# ============================================================
# 25. 词库统计
# ============================================================

lexicon_df = pd.DataFrame(
    lexicon_records
)


lexicon_summary_df = pd.DataFrame(
    [
        {
            "类别":
                category,

            "关键词数":
                len(
                    lexicon[
                        category
                    ]
                )
        }
        for category in category_names
    ]
)


# ============================================================
# 26. 参数说明
# ============================================================

parameter_df = pd.DataFrame(
    [
        {
            "参数":
                "Embedding模型",

            "设置":
                MODEL_NAME
        },

        {
            "参数":
                "向量维度",

            "设置":
                EMBEDDING_DIM
        },

        {
            "参数":
                "文本块目标字符数",

            "设置":
                CHUNK_SIZE
        },

        {
            "参数":
                "相邻文本块重叠字符",

            "设置":
                CHUNK_OVERLAP
        },

        {
            "参数":
                "公司类别得分汇总",

            "设置":
                "该类别相似度最高的前20%文本块均值"
        },

        {
            "参数":
                "余弦相似度",

            "设置":
                "词向量与文本向量均L2标准化后计算点积"
        },

        {
            "参数":
                "关键词类别中心",

            "设置":
                "类别内关键词标准化向量均值后再次L2标准化"
        },

        {
            "参数":
                "词库文件",

            "设置":
                str(
                    lexicon_file
                )
        },

        {
            "参数":
                "公司数量",

            "设置":
                len(
                    company_df
                )
        },

        {
            "参数":
                "文本块总数",

            "设置":
                len(
                    chunk_df
                )
        },
    ]
)


# ============================================================
# 27. 输出Excel
# ============================================================

print(
    "\n"
    + "=" * 80
)

print(
    "第五阶段：输出Excel"
)

print(
    "=" * 80
)


with pd.ExcelWriter(
    OUTPUT_EXCEL,
    engine="openpyxl"
) as writer:

    company_df.to_excel(
        writer,
        sheet_name="公司语义得分",
        index=False
    )

    chunk_df.to_excel(
        writer,
        sheet_name="分段语义得分",
        index=False
    )

    lexicon_summary_df.to_excel(
        writer,
        sheet_name="词库统计",
        index=False
    )

    lexicon_df.to_excel(
        writer,
        sheet_name="关键词明细",
        index=False
    )

    parameter_df.to_excel(
        writer,
        sheet_name="参数说明",
        index=False
    )


# ============================================================
# 28. 热力图
# ============================================================

print(
    "\n开始生成热力图..."
)


score_columns = [
    f"{category}_语义得分"
    for category in category_names
]


heatmap_df = (
    company_df[
        [
            "公司名称"
        ]
        + score_columns
    ]
    .copy()
)


# 为了图中顺序清晰：
# 按Embedding核心方向、最高分排序
sort_df = company_df.copy()


sort_df[
    "_最高得分"
] = sort_df[
    score_columns
].max(
    axis=1
)


sort_df = sort_df.sort_values(
    by=[
        "Embedding核心方向",
        "_最高得分"
    ],
    ascending=[
        True,
        False
    ]
)


matrix = sort_df[
    score_columns
].to_numpy(
    dtype=float
)


companies = (
    sort_df[
        "公司名称"
    ]
    .tolist()
)


plt.rcParams[
    "font.sans-serif"
] = [
    "SimHei",
    "Microsoft YaHei",
    "Arial Unicode MS"
]

plt.rcParams[
    "axes.unicode_minus"
] = False


fig_height = max(
    12,
    len(
        companies
    ) * 0.32
)


fig, ax = plt.subplots(
    figsize=(
        12,
        fig_height
    )
)


im = ax.imshow(
    matrix,
    aspect="auto"
)


ax.set_xticks(
    range(
        len(
            category_names
        )
    )
)

ax.set_xticklabels(
    category_names,
    rotation=20,
    ha="right"
)


ax.set_yticks(
    range(
        len(
            companies
        )
    )
)

ax.set_yticklabels(
    companies,
    fontsize=8
)


ax.set_title(
    "51家金融科技上市公司AI技术布局语义得分热力图",
    fontsize=15,
    pad=15
)


cbar = fig.colorbar(
    im,
    ax=ax
)

cbar.set_label(
    "Embedding语义相似度"
)


plt.tight_layout()


plt.savefig(
    OUTPUT_HEATMAP,
    dpi=300,
    bbox_inches="tight"
)


plt.close()


# ============================================================
# 29. 输出核心方向分布
# ============================================================

direction_count = (
    company_df[
        "Embedding核心方向"
    ]
    .value_counts()
)


print(
    "\n"
    + "=" * 80
)

print(
    "分析完成"
)

print(
    "=" * 80
)


print(
    f"\n公司数量："
    f"{len(company_df)}"
)

print(
    f"文本块数量："
    f"{len(chunk_df)}"
)


print(
    "\nEmbedding核心方向分布："
)

print(
    direction_count
)


print(
    f"\n结果Excel：\n"
    f"{OUTPUT_EXCEL}"
)


print(
    f"\n热力图：\n"
    f"{OUTPUT_HEATMAP}"
)


print(
    f"\n向量缓存：\n"
    f"{CACHE_FILE}"
)


print(
    "\n✅ 预训练Embedding语义分析完成。"
)