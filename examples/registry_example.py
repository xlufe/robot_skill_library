"""示例 1：技能注册与调用。

运行：python3 examples/registry_example.py
"""
from examples._setup import build_system


def main():
    registry, executor, context, adapter = build_system()
    print(f"已注册技能数: {len(registry)}")

    # 按能力域检索
    for category in ("perception", "decision", "planning", "execution", "feedback"):
        skills = registry.query_by_category(category)
        print(f"  {category}: {len(skills)} 个")

    # 按 skill_id 调用
    result = executor.execute("perception.detect_object", {})
    print(f"\n调用 perception.detect_object: {result.status.value}")
    print(f"  检测到物体: {list(result.outputs['objects'].keys())}")
    print(f"  数据来源: {result.source}")

    # 参数错误
    bad = executor.execute("perception.estimate_object_pose", {"object_id": "不存在"})
    print(f"\n错误参数调用: {bad.status.value} / {bad.error_type}")


if __name__ == "__main__":
    main()
