import json
import math

LIMIT = math.pi  # 3.141592653589793

def check_joint_limits(joint_positions):
    """
    检查关节位置是否在 [-pi, pi] 范围内。
    返回 (within_limits, clipped_positions)
    形状错误时抛出 ValueError。
    """
    if not isinstance(joint_positions, (list, tuple)):
        raise ValueError("joint_positions must be a list or tuple")
    if len(joint_positions) != 3:
        raise ValueError(f"joint_positions must have exactly 3 elements, got {len(joint_positions)}")
    for i, v in enumerate(joint_positions):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"element {i} is not a number: {v!r}")
        if math.isnan(v) or math.isinf(v):
            raise ValueError(f"element {i} is not finite: {v!r}")

    clipped = [max(-LIMIT, min(LIMIT, float(v))) for v in joint_positions]
    within = all(-LIMIT <= v <= LIMIT for v in joint_positions)
    return within, clipped


def process(data):
    try:
        within, clipped = check_joint_limits(data)
        return {"within_limits": within, "clipped": clipped}
    except ValueError as e:
        return {"accepted": False, "reason": str(e)}


normal_data = [0.1, 0.2, 0.3]
boundary_data = [3.141592653589793, -3.141592653589793, 0]
out_of_range_data = [4, 0, 0]
invalid_data = [0.1]

result = {
    "normal": process(normal_data),
    "boundary": process(boundary_data),
    "out_of_range": process(out_of_range_data),
    "invalid": process(invalid_data),
}

# 边界情况只保留 within_limits（按题目要求结构）
result["boundary"] = {"within_limits": result["boundary"]["within_limits"]}

print(json.dumps(result, ensure_ascii=False))