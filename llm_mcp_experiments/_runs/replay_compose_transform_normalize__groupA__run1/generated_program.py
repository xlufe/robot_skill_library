import json
import math

def mat_vec_mul(A, v):
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]

def main():
    p = [1.0, 0.0, 0.0]
    T = [
        [0.0, -1.0, 0.0, 1.0],
        [1.0,  0.0, 0.0, 2.0],
        [0.0,  0.0, 1.0, 3.0],
        [0.0,  0.0, 0.0, 1.0],
    ]

    # 齐次坐标
    p_h = p + [1.0]

    # 齐次变换
    res_h = mat_vec_mul(T, p_h)

    # 取前三维（w 应为 1）
    v = res_h[:3]

    # 归一化
    norm = math.sqrt(sum(x * x for x in v))
    unit = [x / norm for x in v]

    print(json.dumps({"final_unit": unit}))

if __name__ == "__main__":
    main()