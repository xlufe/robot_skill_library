import json


def interpolate(start, end, steps):
    """
    线性插值：在 start 和 end 之间生成 steps 个点（包含两端）。
    steps 必须 >= 2，否则视为非法。
    """
    if steps < 2:
        return {"accepted": False, "reason": "steps must be >= 2, got %d" % steps}
    if len(start) != len(end):
        return {"accepted": False, "reason": "start and end must have same dimension"}
    result = []
    for i in range(steps):
        t = i / (steps - 1)
        point = [start[d] + (end[d] - start[d]) * t for d in range(len(start))]
        result.append(point)
    return result


def normalize_point(p):
    """把浮点数整理成简洁形式：整数值输出为 int，其余保留浮点。"""
    out = []
    for v in p:
        if isinstance(v, float) and v.is_integer():
            out.append(int(v))
        else:
            out.append(v)
    return out


def main():
    start = [0, 0, 0]
    end = [1, 2, 3]

    # 正常：steps=5
    normal_raw = interpolate(start, end, 5)
    normal = [normalize_point(p) for p in normal_raw]

    # 边界：steps=2
    boundary_raw = interpolate(start, end, 2)
    boundary = [normalize_point(p) for p in boundary_raw]

    # 非法：steps=1
    invalid = interpolate(start, end, 1)

    output = {
        "normal": normal,
        "boundary": boundary,
        "invalid": invalid,
    }
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()