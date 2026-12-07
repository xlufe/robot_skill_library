import json
import math


def normalize(vector):
    """返回 (norm, unit)；零向量抛出 ValueError。"""
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0:
        raise ValueError("zero vector cannot be normalized")
    unit = [x / norm for x in vector]
    return norm, unit


def process(vector):
    try:
        norm, unit = normalize(vector)
        return {"norm": norm, "unit": unit}
    except ValueError as e:
        return {"accepted": False, "reason": str(e)}


result = {
    "normal": process([3, 4, 0]),
    "boundary": process([5]),
    "invalid": process([0, 0, 0]),
}

print(json.dumps(result, ensure_ascii=False))