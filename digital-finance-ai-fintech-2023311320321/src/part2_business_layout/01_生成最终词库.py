# -*- coding: utf-8 -*-
"""合并三次关键词生成结果，按四类去重生成最终AI金融科技词库。"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

CATEGORIES = ["核心技术", "技术工具与基础设施", "金融应用场景", "安全与合规"]


def add_items(target: dict[str, set[tuple[str, str]]], category: str, items):
    if not isinstance(items, list):
        return
    for item in items:
        if not isinstance(item, dict):
            continue
        cn = item.get("cn") or item.get("chinese") or item.get("中文")
        en = item.get("en") or item.get("english") or item.get("英文")
        if cn and en:
            target[category].add((str(cn).strip(), str(en).strip()))


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_lexicon(file1: Path, file2: Path, file3: Path, output: Path):
    data1, data2, data3 = map(load_json, [file1, file2, file3])
    final_dict = {cat: set() for cat in CATEGORIES}

    for file_data in [data1, data2]:
        for cat in CATEGORIES:
            if cat in file_data:
                add_items(final_dict, cat, file_data[cat])

    if "categories" in data3:
        for group in data3["categories"]:
            cat_name = group.get("name") or group.get("category") or group.get("name_en") or ""
            for std_cat in CATEGORIES:
                if std_cat in cat_name or cat_name in std_cat:
                    add_items(final_dict, std_cat, group.get("keywords", []))
                    break

    result = {
        "categories": [],
        "total_count": 0,
        "metadata": "通过三次独立生成并合并去重，最终得到稳定词库。",
    }
    for cat in CATEGORIES:
        items = sorted(final_dict[cat], key=lambda x: (x[0], x[1]))
        keywords = [{"cn": cn, "en": en} for cn, en in items]
        result["categories"].append({"category": cat, "count": len(keywords), "keywords": keywords})
        result["total_count"] += len(keywords)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"合并完成：{result['total_count']} 个关键词 -> {output}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file1", type=Path, required=True)
    p.add_argument("--file2", type=Path, required=True)
    p.add_argument("--file3", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("最终词库.json"))
    args = p.parse_args()
    build_lexicon(args.file1, args.file2, args.file3, args.output)


if __name__ == "__main__":
    main()
