# AI金融科技上市公司的业务布局与人才需求分析

> 中国农业大学《数字金融模拟实训-暑期实践课程》课程项目

本仓库保存课程报告的**可复现代码、核心数据、结构化结果、Prompt设计与拓展实验**。研究主线为：

**上市公司筛选 → 年报AI语义分析 → AI产品线 → 招聘需求结构化 → AI岗位替代风险 → LinUCB岗位推荐 → QLoRA领域微调**。

## 1. 研究模块

| 模块 | 内容 | 主要方法 |
|---|---|---|
| Part 1 | 公司筛选与数据收集 | Wind统一样本框架、官网与招聘平台核验、Prompt记录 |
| Part 2 | AI业务布局 | 347词领域词库、`text-embedding-v4`、余弦相似度、AI产品结构化提取 |
| Part 3 | 人才需求 | 三版Prompt对照、JSON Schema、7字段招聘结构化 |
| Part 4 | AI就业影响 | DeepSeek任务拆解、七维岗位风险指数、重复评分与敏感性分析 |
| Part 5.1 | 岗位推荐 | Contextual Bandit / LinUCB、20随机种子稳健性检验 |
| Part 5.2 | 小模型微调 | Qwen2.5-1.5B-Instruct、4-bit QLoRA / LoRA |

## 2. 目录结构

```text
.
├─ README.md
├─ SECURITY.md
├─ requirements.txt
├─ requirements-qlora.txt
├─ .env.example
├─ .gitignore
├─ .gitattributes
├─ docs/
│  ├─ Prompt设计文档.md
│  ├─ AI替代风险评估Prompt与模型说明.md
│  ├─ DATA_NOTES.md
│  ├─ REPOSITORY_CHECK.md
│  └─ UPLOAD_TO_GITHUB.md
├─ data/
│  ├─ part2_business_layout/
│  │  ├─ 最终词库.json
│  │  ├─ 公司年报_Embedding标准化文本.xlsx
│  │  ├─ embedding_texts/              # 51家公司标准化TXT
│  │  ├─ raw_management_txt/            # 可选：AI产品提取原始清洗TXT
│  │  └─ raw_management_pdfs/           # 可选：异常文本修复用PDF
│  └─ part3_talent_demand/
│     └─ 招聘岗位汇总.xlsx              # 119条招聘岗位
├─ src/
│  ├─ part2_business_layout/
│  ├─ part3_talent_demand/
│  ├─ part4_ai_risk/
│  └─ part5_bonus/
├─ notebooks/
│  └─ part5_bonus/qlora/
├─ outputs/
│  ├─ part2_business_layout/
│  ├─ part3_talent_demand/
│  ├─ part4_ai_risk/
│  └─ part5_bonus/
└─ tools/
   └─ validate_repository.py
```

## 3. 提交前快速自检

仓库根目录运行：

```bash
python tools/validate_repository.py
```

该脚本**不会调用任何外部API**，会检查：347词库、51份标准化TXT、QLoRA 95/24划分、训练/测试是否重叠、Python源码语法、API Key泄露和正式代码中的本机绝对路径。详细记录见 `docs/REPOSITORY_CHECK.md`。

## 4. 环境安装

### 4.1 普通实验（Part 2—Part 5.1）

建议 Python 3.10/3.11：

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 4.2 QLoRA实验（Part 5.2）

QLoRA建议在AutoDL/Jupyter GPU环境独立运行：

```bash
pip install -r requirements-qlora.txt
```

实验配置见 `notebooks/part5_bonus/qlora/experiment_config.json`。原实验核心参数包括：随机种子20260808、LoRA Rank=16、Alpha=16、3 Epoch、有效Batch Size=8。

## 5. API Key设置

仓库**不保存任何真实密钥**。需要调用在线模型时，通过环境变量设置：

```powershell
$env:DEEPSEEK_API_KEY="YOUR_KEY"
$env:DASHSCOPE_API_KEY="YOUR_KEY"
```

可选模型名和Base URL配置见 `.env.example`。如果API供应商后续调整模型别名，可通过环境变量覆盖，不需要把密钥写进代码。

## 6. 推荐复现顺序

### 6.1 Part 2：年报AI业务布局

仓库已提供正式347词词库和51家公司标准化文本，因此主结果复现不要求重新处理所有年报PDF。

```bash
python src/part2_business_layout/03_预训练Embedding语义分析.py
```

该步骤需要 `DASHSCOPE_API_KEY`；运行后会重新生成Embedding结果及热力图。

AI产品线提取：

```bash
python src/part2_business_layout/04_AI产品线提取.py
```

该步骤还需要正式实验使用的 `data/part2_business_layout/raw_management_txt/`。仓库没有重复分发该批原始第三节文本，但已保存最终产品线结果供下游复核。详见 `docs/DATA_NOTES.md`。

财务与AI产品布局统计复核：

```bash
python src/part2_business_layout/05_财务数据与AI布局对比分析.py
```

最终合并口径已统一 `ST信源→北信源`、`ST荣科→荣科科技`。

`02_年报Embedding文本异常修复_可选.py` 仅用于少数PDF提取异常公司的修复，不是主流程必跑步骤。

### 6.2 Part 3：人才需求结构化

```bash
python src/part3_talent_demand/01_Prompt模型设计.py
python src/part3_talent_demand/02_AI技术栈准确率验证.py
```

第一条命令需要 `DEEPSEEK_API_KEY`。三套正式Prompt文本见 `docs/Prompt设计文档.md`。

### 6.3 Part 4：AI替代风险

```bash
python src/part4_ai_risk/01_AI替代风险评估.py --input data/part3_talent_demand/招聘岗位汇总.xlsx --runs 3 --batch-size 2
```

该步骤需要 `DEEPSEEK_API_KEY`。风险指数只用于样本内部相对比较，不解释为现实中的岗位消失概率。模型说明见 `docs/AI替代风险评估Prompt与模型说明.md`。

### 6.4 Part 5.1：LinUCB岗位推荐

```bash
python src/part5_bonus/01_岗位推荐特征构建.py
python src/part5_bonus/02_LinUCB岗位推荐主实验.py
python src/part5_bonus/03_岗位推荐稳健性检验.py
```

这三步不需要外部API。稳健性实验固定使用20个随机种子（20260801—20260820）。

### 6.5 Part 5.2：QLoRA领域微调

进入 `notebooks/part5_bonus/qlora/`，依次运行：

1. `01_Qwen2.5_QLoRA训练与评估.ipynb`
2. `02_QLoRA实验结果绘图.ipynb`

同目录已提供：

- `train.jsonl`：95条训练数据；
- `test.jsonl`：24条独立测试数据；
- `split_info.xlsx`：训练/测试划分；
- `experiment_config.json`：实验参数；
- `environment_record.json`：本次AutoDL实际软件/硬件环境记录；
- 微调前后核心评价结果表。

完整基础模型和Adapter权重不上传GitHub，Notebook可重新训练生成。

## 7. 核心实验口径

- 公司样本：51家A股金融科技上市公司；
- AI金融科技词库：4类，共347条词项；
- 年报Embedding：`text-embedding-v4`，1024维；
- 年报Embedding文本：51家公司，共1921个分析文本块；
- AI产品线：166条产品记录，覆盖33家公司；
- 招聘岗位：119条；
- AI替代风险：七维任务级评分 + 三轮聚合 + 权重敏感性分析；
- LinUCB：500轮离线模拟，20随机种子稳健性检验；
- QLoRA：95条训练 + 24条独立测试，随机种子20260808。


部分从最上游重新运行的步骤还需要额外原始输入，详见 `docs/DATA_NOTES.md`。仓库保留最终结构化结果，因此主要统计、风险分析、推荐实验和QLoRA评价可以复核。

