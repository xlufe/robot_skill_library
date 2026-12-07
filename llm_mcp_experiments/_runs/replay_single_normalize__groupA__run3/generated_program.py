import json
import math

def normalize(vector):
    """
    对向量进行归一化。
    返回 (accepted, norm, unit_or_reason)
    - 若向量为零向量，则拒绝，返回 (False, 0.0, reason)
    - 否则返回 (True, norm, unit_vector)
    """
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return False, 0.0, "zero vector cannot be normalized (norm is 0)"
    unit = [x / norm for x in vector]
    return True, norm, unit

def process(vector):
    accepted, norm, result = normalize(vector)
    if accepted:
        return {"norm": norm, "unit": result}
    else:
        return {"accepted": False, "reason": result}

# 三类数据
normal_vec = [3, 4, 0]
boundary_vec = [5]
invalid_vec = [0, 0, 0]

output = {
    "normal": process(normal_vec),
    "boundary": process(boundary_vec),
    "invalid": process(invalid_vec),
}

print(json.dumps(output))