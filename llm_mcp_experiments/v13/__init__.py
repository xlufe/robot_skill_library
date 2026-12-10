"""Robot Skill Library v1.3 独立实验体系。

模块：
- experiments：E01–E09 矩阵与预期结果
- recovery：恢复状态机
- provenance：关键动作 provenance 校验
- audit：MCP 工具调用审计（LLM vs 内部）
- verifier（上级目录）：独立 Task Oracle 与数值复算
- naming：v1.3 文件命名/run 编号
- runner：实验执行编排（默认只支持 --plan，不自动执行）
- known_defects：已知技能缺陷登记
"""
from __future__ import annotations

VERSION = "v1.3"
SCHEMA_VERSION = "1.3"

__all__ = ["VERSION", "SCHEMA_VERSION"]
