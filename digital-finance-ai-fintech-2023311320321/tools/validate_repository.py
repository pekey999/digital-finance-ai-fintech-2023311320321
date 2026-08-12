# -*- coding: utf-8 -*-
"""轻量仓库自检：不调用任何外部API。"""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

errors: list[str] = []
notes: list[str] = []


def ok(name: str, condition: bool, detail: str = "") -> None:
    mark = "PASS" if condition else "FAIL"
    print(f"[{mark}] {name}" + (f" — {detail}" if detail else ""))
    if not condition:
        errors.append(name + (f": {detail}" if detail else ""))


# 1. 核心目录 / 文件
required = [
    ROOT / "README.md",
    ROOT / ".gitignore",
    ROOT / ".env.example",
    ROOT / "requirements.txt",
    ROOT / "requirements-qlora.txt",
    ROOT / "docs" / "Prompt设计文档.md",
    ROOT / "data" / "part2_business_layout" / "最终词库.json",
    ROOT / "data" / "part3_talent_demand" / "招聘岗位汇总.xlsx",
    ROOT / "outputs" / "part4_ai_risk" / "AI替代风险评估结果.xlsx",
]
for p in required:
    ok(f"存在 {p.relative_to(ROOT)}", p.exists())

# 2. 347词库
lex = ROOT / "data" / "part2_business_layout" / "最终词库.json"
if lex.exists():
    data = json.loads(lex.read_text(encoding="utf-8"))
    expected = {"核心技术": 86, "技术工具与基础设施": 82, "金融应用场景": 97, "安全与合规": 82}
    got = {g.get("category"): int(g.get("count", -1)) for g in data.get("categories", [])}
    ok("词库总数=347", int(data.get("total_count", -1)) == 347, str(data.get("total_count")))
    ok("词库四类数量正确", got == expected, str(got))

# 3. 51家公司文本
text_dir = ROOT / "data" / "part2_business_layout" / "embedding_texts"
texts = sorted(text_dir.glob("*.txt")) if text_dir.exists() else []
ok("Embedding标准化TXT=51份", len(texts) == 51, f"实际 {len(texts)}")

# 4. QLoRA数据
qlora = ROOT / "notebooks" / "part5_bonus" / "qlora"
def load_jsonl(path: Path):
    result = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            result.append(json.loads(line))
    return result

train_path = qlora / "train.jsonl"
test_path = qlora / "test.jsonl"
if train_path.exists() and test_path.exists():
    train = load_jsonl(train_path)
    test = load_jsonl(test_path)
    ok("QLoRA训练样本=95", len(train) == 95, f"实际 {len(train)}")
    ok("QLoRA测试样本=24", len(test) == 24, f"实际 {len(test)}")
    sig = lambda x: hashlib.sha256((str(x.get("input", "")) + "\n" + str(x.get("output", ""))).encode("utf-8")).hexdigest()
    overlap = set(map(sig, train)) & set(map(sig, test))
    ok("QLoRA训练/测试无重叠", not overlap, f"重叠 {len(overlap)}")

# 5. 源码语法（compile）
py_files = sorted((ROOT / "src").rglob("*.py"))
syntax_bad = []
for p in py_files:
    try:
        compile(p.read_text(encoding="utf-8"), str(p), "exec")
    except Exception as e:
        syntax_bad.append(f"{p.relative_to(ROOT)}: {e}")
ok("src下Python源码语法检查", not syntax_bad, "; ".join(syntax_bad[:3]))

# 6. 敏感信息 / 本机绝对路径扫描
scan_ext = {".py", ".md", ".txt", ".json", ".jsonl", ".csv", ".ipynb"}
secret_re = re.compile(r"sk-[A-Za-z0-9._-]{16,}")
path_re = re.compile(r"(?:[A-Za-z]:\\(?:Users\\|大三下\\)|/home/[^/\s]+/|/root/)")
secret_hits = []
path_hits = []
scan_roots = [ROOT / "src", ROOT / "notebooks", ROOT / "docs"]
for scan_root in scan_roots:
    for p in scan_root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in scan_ext:
            continue
        if p.name in {".env.example", "UPLOAD_TO_GITHUB.md"}:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if secret_re.search(text):
            secret_hits.append(str(p.relative_to(ROOT)))
        if path_re.search(text):
            path_hits.append(str(p.relative_to(ROOT)))
ok("未发现真实sk-* API Key", not secret_hits, ", ".join(secret_hits[:5]))
ok("未发现需清理的本机绝对路径", not path_hits, ", ".join(path_hits[:5]))

print("\n" + "=" * 72)
if errors:
    print(f"仓库自检未通过：{len(errors)}项问题")
    for e in errors:
        print("-", e)
    sys.exit(1)
else:
    print("仓库自检通过：核心文件、数据口径、QLoRA划分、源码语法与密钥扫描均正常。")
