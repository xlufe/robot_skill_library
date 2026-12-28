#!/usr/bin/env python3
"""CLI for independent MCP replay statistics and before/after comparison."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robot_skill_mcp.replay import (
    compare_before_after,
    load_fixture,
    replay_fixture,
    summarize_historical_baseline,
)

DEFAULT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "exp_lib_1_mcp_replay.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run independent offline MCP replay statistics (stratified by tool and skill_id)."
    )
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE, help="Path to replay fixture JSON")
    parser.add_argument("--no-cache", action="store_true", help="Disable per-context pure computation cache")
    parser.add_argument(
        "--skip-ik-execute",
        action="store_true",
        help="Skip execute_skill replay (fast search/list/metadata-only comparison)",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write full JSON report")
    args = parser.parse_args(argv)

    fixture = load_fixture(args.fixture)
    baseline = summarize_historical_baseline(fixture)
    after = replay_fixture(
        fixture,
        execution_mode="offline",
        enable_pure_cache=not args.no_cache,
        include_execute_skill=not args.skip_ik_execute,
    )
    comparison = compare_before_after(baseline, after)
    report = {"baseline": baseline, "after": after, "comparison": comparison}

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== MCP Offline Replay Before vs After ===")
    print(f"Fixture: {args.fixture}")
    for tool, stats in comparison["tool_comparison"].items():
        print(
            f"  [tool={tool:18s}] calls: {stats['before_calls']} -> {stats['after_calls']} "
            f"(cache_hits={stats['after_cache_hits']}) | "
            f"dur_ms: {stats['before_total_duration_ms']:.1f} -> {stats['after_total_duration_ms']:.1f} | "
            f"avg_chars: {stats['before_avg_response_chars']:.0f} -> {stats['after_avg_response_chars']:.0f}"
        )
    sc = comparison["search_comparison"]
    print(
        f"  [search_skills] total={sc['total_queries']} | "
        f"no_match: {sc['before_no_match_count']} -> {sc['after_no_match_count']} | "
        f"false_positives: {sc['before_false_positive_count']} -> {sc['after_false_positive_count']} | "
        f"capability_boundary: {sc['before_capability_boundary_count']} -> {sc['after_capability_boundary_count']}"
    )
    for sid, pair in comparison["skill_comparison"].items():
        b = pair["before"] or {}
        a = pair["after"] or {}
        if b.get("execute_count") or a.get("execute_count"):
            print(
                f"  [skill={sid}] exec: {b.get('execute_count', 0)} -> {a.get('execute_count', 0)} | "
                f"converged: {b.get('converged_count', 0)} -> {a.get('converged_count', 0)} | "
                f"cache_hits={a.get('cache_hit_count', 0)} | "
                f"dur_ms: {b.get('total_duration_ms', 0):.1f} -> {a.get('total_duration_ms', 0):.1f}"
            )
    print(f"Note: {comparison['scope_note']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
