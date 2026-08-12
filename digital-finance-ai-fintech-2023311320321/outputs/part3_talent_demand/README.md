# Part 3 输出说明

当前仓库直接保留最终版结构化输出 `output_最终版_final.csv`。

如需完整复现“基础版 → 进阶版 → 最终版”三Prompt对照，请设置 `DEEPSEEK_API_KEY` 后运行：

```bash
python src/part3_talent_demand/01_Prompt模型设计.py
```

脚本会在本目录生成：

- `output_基础版_basic.csv`
- `output_进阶版_enhanced.csv`
- `output_最终版_final.csv`

随后可运行 `02_AI技术栈准确率验证.py` 进行对照统计。
