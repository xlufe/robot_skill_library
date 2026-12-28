# Robot Skill Library Workspace Rules

## Dual-Location Progress Sync (Windows <-> WSL Ubuntu-26.04)

本项目的代码、测试、配置与文档必须在以下两个目录**同步保存进度**：

- **本地 Windows 目录**：`D:\桌面\mind_workroom\lib\robot_skill_library`
- **WSL Ubuntu-26.04 项目目录（通过 Windows UNC 文件访问协议）**：`\\wsl$\Ubuntu-26.04\home\xlufe\rll_full\lib\robot_skill_library`（在 WSL 内部对应 `/home/xlufe/rll_full/lib/robot_skill_library`）

### 执行约定

1. **读写访问方式**：在 Windows 侧优先直接通过 UNC 路径 `\\wsl$\Ubuntu-26.04\home\xlufe\rll_full\lib\robot_skill_library` 访问 WSL 文件（9P/UNC 文件共享协议），无需绕路打包或手动拷贝。
2. **修改前检查**：开始改动前，运行同步检查确认两侧没有未合并的进度：
   ```powershell
   python scripts/sync_wsl.py --check
   ```
3. **修改后同步**：在本目录或 WSL 目录完成代码/测试/配置/文档修改后，立即同步到另一侧，确保两边保持一致：
   ```powershell
   # 双向按最新修改时间同步（默认）
   python scripts/sync_wsl.py

   # 或显式指定方向
   python scripts/sync_wsl.py --mode win-to-wsl
   python scripts/sync_wsl.py --mode wsl-to-win
   ```
4. **默认排除项（不自动同步）**：`.env`（本地密钥，保留 `.env.example`）、`runs/`、`_runs/`、`.venv/`、`venv/`、`__pycache__/`、`.pytest_cache/`、`.mypy_cache/`、`*.egg-info/`、`build/`、`dist/`、`.git/`、`.workbuddy/`、`.idea/`、`.vscode/`、`MUJOCO_LOG.TXT`。如需同步运行产物，显式加 `--include-runs`。
