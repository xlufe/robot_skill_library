import json
import math

LIMIT = math.pi  # 3.141592653589793


def check_joint_limits(joint_positions):
    """检查关节位置是否在 [-pi, pi] 内，返回 (within_limits, clipped) 或抛出 ValueError。"""
    if not isinstance(joint_positions, (list, tuple)):
        raise ValueError("joint_positions must be a list or tuple")
    if len(joint_positions) != 3:
        raise ValueError(
            f"joint_positions must have exactly 3 elements, got {len(joint_positions)}"
        )
    for v in joint_positions:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("joint_positions must contain only numbers")
        if math.isnan(v) or math.isinf(v):
            raise ValueError("joint_positions must be finite numbers")

    clipped = [min(max(float(v), -LIMIT), LIMIT) for v in joint_positions]
    within = all(-LIMIT <= float(v) <= LIMIT for v in joint_positions)
    return within, clipped


def run_case(data):
    try:
        within, clipped = check_joint_limits(data)
        return {"within_limits": within, "clipped": clipped}
    except ValueError as e:
        return {"accepted": False, "reason": str(e)}


normal = [0.1, 0.2, 0.3]
boundary = [3.141592653589793, -3.141592653589793, 0]
out_of_range = [4, 0, 0]
invalid = [0.1]

result = {
    "normal": run_case(normal),
    "boundary": run_case(boundary),
    "out_of_range": run_case(out_of_range),
    "invalid": run_case(invalid),
}

# 边界用例按任务要求只保留 within_limits 字段
result["boundary"] = {"within_limits": result["boundary"]["within_limits"]}

print(json.dumps(result, ensure_ascii=False))