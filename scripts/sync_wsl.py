#!/usr/bin/env python3
"""Synchronize robot_skill_library progress between local Windows and WSL Ubuntu-26.04 via UNC.

Default paths:
- Windows local: D:\\桌面\\mind_workroom\\lib\\robot_skill_library
- WSL via UNC:   \\\\wsl$\\Ubuntu-26.04\\home\\xlufe\\rll_full\\lib\\robot_skill_library

When executed inside WSL Linux, automatically falls back to:
- Windows mount: /mnt/d/桌面/mind_workroom/lib/robot_skill_library
- WSL native:    /home/xlufe/rll_full/lib/robot_skill_library
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import os
import shutil
import sys
from pathlib import Path

DEFAULT_DISTRO = "Ubuntu-26.04"
DEFAULT_WIN_DIR = Path(r"D:\桌面\mind_workroom\lib\robot_skill_library")
DEFAULT_WSL_UNC = Path(rf"\\wsl$\{DEFAULT_DISTRO}\home\xlufe\rll_full\lib\robot_skill_library")
DEFAULT_WIN_MNT = Path("/mnt/d/桌面/mind_workroom/lib/robot_skill_library")
DEFAULT_WSL_NATIVE = Path("/home/xlufe/rll_full/lib/robot_skill_library")

BASE_IGNORE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "build",
    "dist",
    ".eggs",
    "htmlcov",
    ".idea",
    ".vscode",
    ".workbuddy",
}

BASE_IGNORE_DIR_PATTERNS = ("*.egg-info",)

RUN_DIRS = {"runs", "_runs"}

BASE_IGNORE_FILE_PATTERNS = (
    "*.pyc",
    "*.pyo",
    "*.pyd",
    "*$py.class",
    "*.swp",
    ".coverage",
    "MUJOCO_LOG.TXT",
    ".DS_Store",
    "Thumbs.db",
)

ENV_PATTERNS = (".env", ".env.*")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _should_ignore_dir(name: str, ignore_dirs: set[str]) -> bool:
    if name in ignore_dirs:
        return True
    return any(fnmatch.fnmatch(name, pat) for pat in BASE_IGNORE_DIR_PATTERNS)


def _should_ignore_file(name: str, include_env: bool) -> bool:
    for pat in BASE_IGNORE_FILE_PATTERNS:
        if fnmatch.fnmatch(name, pat):
            return True
    if not include_env and name != ".env.example":
        for pat in ENV_PATTERNS:
            if fnmatch.fnmatch(name, pat):
                return True
    return False


def scan_tree(root: Path, *, include_runs: bool, include_env: bool) -> dict[str, tuple[int, float]]:
    ignore_dirs = set(BASE_IGNORE_DIRS)
    if not include_runs:
        ignore_dirs |= RUN_DIRS

    files: dict[str, tuple[int, float]] = {}
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if not _should_ignore_dir(d, ignore_dirs))
        dp_path = Path(dp)
        for fn in sorted(fns):
            if _should_ignore_file(fn, include_env=include_env):
                continue
            p = dp_path / fn
            rel = p.relative_to(root).as_posix()
            st = p.stat()
            files[rel] = (st.st_size, st.st_mtime)
    return files


def copy_file_safe(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    try:
        st = src.stat()
        os.utime(dst, (st.st_atime, st.st_mtime))
    except OSError:
        # Some UNC/9P mounts may reject setting timestamps; content is already copied.
        pass


def resolve_default_dirs() -> tuple[Path, Path]:
    if os.name == "nt":
        return DEFAULT_WIN_DIR, DEFAULT_WSL_UNC
    return DEFAULT_WIN_MNT, DEFAULT_WSL_NATIVE


def main(argv: list[str] | None = None) -> int:
    default_win, default_wsl = resolve_default_dirs()
    parser = argparse.ArgumentParser(
        description="Sync robot_skill_library between Windows and WSL Ubuntu-26.04 (UNC)."
    )
    parser.add_argument(
        "--mode",
        choices=("bidirectional", "win-to-wsl", "wsl-to-win"),
        default="bidirectional",
        help="Sync direction (default: bidirectional, newest mtime wins on diff).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Report differences without modifying files (exit 2 if out of sync).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned copy actions without modifying files.",
    )
    parser.add_argument(
        "--include-runs",
        action="store_true",
        help="Include runs/ and _runs/ directories.",
    )
    parser.add_argument(
        "--include-env",
        action="store_true",
        help="Include .env files (excluded by default for safety).",
    )
    parser.add_argument(
        "--win-dir",
        type=Path,
        default=default_win,
        help=f"Windows project path (default: {default_win})",
    )
    parser.add_argument(
        "--wsl-dir",
        type=Path,
        default=default_wsl,
        help=f"WSL project path (default: {default_wsl})",
    )
    args = parser.parse_args(argv)

    win_dir: Path = args.win_dir
    wsl_dir: Path = args.wsl_dir

    try:
        win_exists = win_dir.exists()
    except OSError as exc:
        print(f"[ERROR] Cannot access Windows directory {win_dir}: {exc}", file=sys.stderr)
        return 1
    if not win_exists:
        print(f"[ERROR] Windows directory not found: {win_dir}", file=sys.stderr)
        return 1

    try:
        wsl_exists = wsl_dir.exists()
    except OSError as exc:
        print(f"[ERROR] Cannot access WSL UNC path {wsl_dir}: {exc}", file=sys.stderr)
        print(
            "Hint: UNC access (\\\\wsl$\\<distro>\\...) requires network/UNC filesystem permission.",
            file=sys.stderr,
        )
        return 1
    if not wsl_exists:
        print(f"[ERROR] WSL directory not accessible: {wsl_dir}", file=sys.stderr)
        print(
            "Hint: Ensure WSL Ubuntu-26.04 is available via UNC (\\\\wsl$\\Ubuntu-26.04\\...).",
            file=sys.stderr,
        )
        return 1

    win_files = scan_tree(win_dir, include_runs=args.include_runs, include_env=args.include_env)
    wsl_files = scan_tree(wsl_dir, include_runs=args.include_runs, include_env=args.include_env)

    all_keys = sorted(set(win_files) | set(wsl_files))
    actions: list[tuple[str, str, Path, Path]] = []

    for rel in all_keys:
        in_win = rel in win_files
        in_wsl = rel in wsl_files
        win_path = win_dir / rel
        wsl_path = wsl_dir / rel

        if in_win and not in_wsl:
            if args.mode in ("bidirectional", "win-to-wsl"):
                actions.append(("WIN -> WSL (new)", rel, win_path, wsl_path))
            else:
                actions.append(("SKIP (only WIN)", rel, win_path, wsl_path))
        elif in_wsl and not in_win:
            if args.mode in ("bidirectional", "wsl-to-win"):
                actions.append(("WSL -> WIN (new)", rel, wsl_path, win_path))
            else:
                actions.append(("SKIP (only WSL)", rel, wsl_path, win_path))
        else:
            if _file_sha256(win_path) == _file_sha256(wsl_path):
                continue
            if args.mode == "win-to-wsl":
                actions.append(("WIN -> WSL (upd)", rel, win_path, wsl_path))
            elif args.mode == "wsl-to-win":
                actions.append(("WSL -> WIN (upd)", rel, wsl_path, win_path))
            else:
                win_mtime = win_files[rel][1]
                wsl_mtime = wsl_files[rel][1]
                if wsl_mtime > win_mtime:
                    actions.append(("WSL -> WIN (newer)", rel, wsl_path, win_path))
                elif win_mtime > wsl_mtime:
                    actions.append(("WIN -> WSL (newer)", rel, win_path, wsl_path))
                else:
                    actions.append(("CONFLICT (same mtime)", rel, win_path, wsl_path))

    if not actions:
        print(f"[OK] In sync ({len(all_keys)} files checked).")
        print(f"  WIN: {win_dir}")
        print(f"  WSL: {wsl_dir}")
        return 0

    print(f"Found {len(actions)} difference(s) between:")
    print(f"  WIN: {win_dir}")
    print(f"  WSL: {wsl_dir}")
    for kind, rel, _, _ in actions:
        print(f"  [{kind}] {rel}")

    if args.check or args.dry_run:
        return 2 if args.check else 0

    conflicts = [a for a in actions if a[0].startswith("CONFLICT")]
    if conflicts:
        print(
            "[ERROR] Resolve same-mtime conflicts using --mode win-to-wsl or --mode wsl-to-win.",
            file=sys.stderr,
        )
        return 3

    copied = 0
    for kind, rel, src, dst in actions:
        if kind.startswith("SKIP"):
            continue
        copy_file_safe(src, dst)
        copied += 1

    print(f"[DONE] Copied {copied} file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
