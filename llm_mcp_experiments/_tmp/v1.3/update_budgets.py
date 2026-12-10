"""一次性整改脚本：调整 v1.3 实验 token 预算（D-02）。执行后删除。"""
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[3]
TARGET = ROOT / "llm_mcp_experiments" / "v13" / "experiments.py"
REPLACEMENTS = [
    ("budget=_budget(max_turns=20, token_budget=50000),",
     "budget=_budget(max_turns=20, token_budget=80000),"),
    # E06：spatial 实验（E02 同为 25/60000，保持不动）
    ('budget=_budget(max_turns=25, token_budget=60000),\n'
     '        source_code=("llm_mcp_experiments/v13/runner.py",\n'
     '                     "llm_mcp_experiments/verifier.py"),\n'
     '        tags=("spatial", "oracle"),',
     'budget=_budget(max_turns=25, token_budget=180000),\n'
     '        source_code=("llm_mcp_experiments/v13/runner.py",\n'
     '                     "llm_mcp_experiments/verifier.py"),\n'
     '        tags=("spatial", "oracle"),'),
    ("budget=_budget(max_turns=30, token_budget=80000),",
     "budget=_budget(max_turns=30, token_budget=200000),"),
    ("budget=_budget(max_turns=20, token_budget=40000),",
     "budget=_budget(max_turns=20, token_budget=80000),"),
]

text = TARGET.read_text(encoding="utf-8")
for old, new in REPLACEMENTS:
    count = text.count(old)
    if count != 1:
        sys.exit(f"unexpected count {count} for {old!r}")
    text = text.replace(old, new)
TARGET.write_text(text, encoding="utf-8")
print("updated budgets")
