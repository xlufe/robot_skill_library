"""检查 E06 budget 行上下文（临时脚本，执行后删除）。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
text = (ROOT / "llm_mcp_experiments" / "v13" / "experiments.py").read_text(encoding="utf-8")
start = text.find('"E06"')
segment = text[start:start + 2000]
index = segment.find("budget=")
print(repr(segment[index - 120:index + 340]))
