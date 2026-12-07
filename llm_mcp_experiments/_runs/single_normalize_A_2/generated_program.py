import json
import math

def normalize(vector):
    """
    对向量进行归一化。
    返回 (accepted, norm, unit, reason)
    """
    if not isinstance(vector, (list, tuple)):
        return False, None, None, "输入不是向量（应为数值列表）"
    if len(vector) == 0:
        return False, None, None, "空向量无法归一化"
    for x in vector:
        if not isinstance(x, (int, float)) or isinstance(x, bool):
            return False, None, None, "向量包含非数值元素"
        if math.isnan(x) or math.isinf(x):
            return False, None, None, "向量包含 NaN 或无穷大"
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return False, None, None, "零向量无法归一化（模长为 0）"
    unit = [x / norm for x in vector]
    return True, norm, unit, None

def process(vector):
    accepted, norm, unit, reason = normalize(vector)
    if accepted:
        return {"norm": norm, "unit": unit}
    else:
        return {"accepted": False, "reason": reason}

result = {
    "normal": process([3, 4, 0]),
    "boundary": process([5]),
    "invalid": process([0, 0, 0]),
}

print(json.dumps(result, ensure_ascii=False))