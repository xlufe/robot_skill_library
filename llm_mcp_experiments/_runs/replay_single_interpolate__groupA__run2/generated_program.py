import json


def interpolate(start, end, steps):
    """
    在 start 和 end 之间做线性插值，返回 steps 个点（包含两端）。
    steps 必须 >= 2，否则视为非法。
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
        # 将整数值规范为 int，其余保留 float
        point = [int(v) if float(v).is_integer() else v for v in point]
        points.append(point)
    return points


def main():
    start = [0, 0, 0]
    end = [1, 2, 3]

    # 正常：steps=5
    normal = interpolate(start, end, 5)

    # 边界：steps=2
    boundary = interpolate(start, end, 2)

    # 非法：steps=1
    invalid_result = interpolate(start, end, 1)
    if invalid_result is None:
        invalid = {
            "accepted": False,
            "reason": "steps must be >= 2, got 1"
        }
    else:
        invalid = {"accepted": True, "result": invalid_result}

    result = {
        "normal": normal,
        "boundary": boundary,
        "invalid": invalid
    }

    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()