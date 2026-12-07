import json
import math

# 关节限位：每个关节允许范围为 [-pi, pi]
LIMIT = math.pi

def validate_shape(joint_positions):
    """检查输入是否为长度为 3 的数值列表。返回 (ok, reason)。"""
    if not isinstance(joint_positions, (list, tuple)):
        return False, "joint_positions must be a list or tuple"
    if len(joint_positions) != 3:
        return False, f"joint_positions must have length 3, got {len(joint_positions)}"
    for i, v in enumerate(joint_positions):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False, f"joint_positions[{i}] must be a number"
        if not math.isfinite(v):
            return False, f"joint_positions[{i}] must be finite"
    return True, ""

def check_joint_limits(joint_positions):
    """
    检查关节位置是否在限位内，并给出裁剪结果。
    返回 dict: within_limits, clipped
    """
    ok, reason = validate_shape(joint_positions)
    if not ok:
        raise ValueError(reason)

    clipped = [max(-LIMIT, min(LIMIT, float(v))) for v in joint_positions]
    within = all(abs(float(v)) <= LIMIT for v in joint_positions)
    return {"within_limits": within, "clipped": clipped}

def safe_check(joint_positions):
    """对外接口：非法输入返回 accepted=false，合法输入返回检查结果。"""
    ok, reason = validate_shape(joint_positions)
    if not ok:
        return {"accepted": False, "reason": reason}
    return check_joint_limits(joint_positions)

# 三类合法数据 + 一类非法数据
normal_input = [0.1, 0.2, 0.3]
boundary_input = [3.141592653589793, -3.141592653589793, 0]
out_of_range_input = [4, 0, 0]
invalid_input = [0.1]

normal_result = safe_check(normal_input)
boundary_result = safe_check(boundary_input)
out_of_range_result = safe_check(out_of_range_input)
invalid_result = safe_check(invalid_input)

# 按任务要求组装输出
output = {
    "normal": {
        "within_limits": normal_result["within_limits"],
        "clipped": normal_result["clipped"],
    },
    "boundary": {
        "within_limits": boundary_result["within_limits"],
    },
    "out_of_range": {
        "within_limits": out_of_range_result["within_limits"],
        "clipped": out_of_range_result["clipped"],
    },
    "invalid": {
        "accepted": invalid_result["accepted"],
        "reason": invalid_result["reason"],
    },
}

print(json.dumps(output, ensure_ascii=False))