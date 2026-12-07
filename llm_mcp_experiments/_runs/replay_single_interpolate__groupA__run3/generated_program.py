import json

def interpolate(start, end, steps):
    """
    在 start 和 end 之间生成 steps 个等间距点（包含两端）。
    要求 steps >= 2，否则视为非法。
    """
    if steps < 2:
        return None
    points = []
    for i in range(steps):
        t = i / (steps - 1)
        point = [
            start[d] + (end[d] - start[d]) * t
            for d in range(len(start))
        ]
        points.append(point)
    return points

def normalize_point(p):
    """将浮点数整理为整数（若为整数值）或保留浮点。"""
    result = []
    for v in p:
        if isinstance(v, float) and v.is_integer():
            result.append(int(v))
        else:
            result.append(v)
    return result

def main():
    start = [0, 0, 0]
    end = [1, 2, 3]

    # 正常情况
    normal_raw = interpolate(start, end, 5)
    normal = [normalize_point(p) for p in normal_raw]

    # 边界情况
    boundary_raw = interpolate(start, end, 2)
    boundary = [normalize_point(p) for p in boundary_raw]

    # 非法情况
    invalid_raw = interpolate(start, end, 1)
    if invalid_raw is None:
        invalid = {
            "accepted": False,
            "reason": "steps must be >= 2, got 1"
        }
    else:
        invalid = {"accepted": True, "points": invalid_raw}

    output = {
        "normal": normal,
        "boundary": boundary,
        "invalid": invalid
    }
    print(json.dumps(output, ensure_ascii=False))

if __name__ == "__main__":
    main()