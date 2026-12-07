import json
import math

def forward_kinematics(q, lengths):
    x = 0.0
    y = 0.0
    theta = 0.0
    for qi, li in zip(q, lengths):
        theta += qi
        x += li * math.cos(theta)
        y += li * math.sin(theta)
    return [x, y]

def jacobian(q, lengths):
    # 2x3 Jacobian for planar 3R arm
    thetas = []
    theta = 0.0
    for qi in q:
        theta += qi
        thetas.append(theta)

    J = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for j in range(3):
        # 关节 j 影响所有 i >= j 的连杆
        for i in range(j, 3):
            li = lengths[i]
            th = thetas[i]
            J[0][j] += -li * math.sin(th)
            J[1][j] += li * math.cos(th)
    return J

def check_limits(q, lower, upper):
    return all(lo <= qi <= hi for qi, lo, hi in zip(q, lower, upper))

def main():
    q = [0.1, 0.2, 0.3]
    lengths = [0.3, 0.25, 0.15]

    pos = forward_kinematics(q, lengths)
    J = jacobian(q, lengths)

    # 默认关节限位（题目未给出，采用常见 ±2.9 rad）
    lower = [-2.9, -2.9, -2.9]
    upper = [2.9, 2.9, 2.9]
    within = check_limits(q, lower, upper)

    result = {
        "end_effector_position": pos,
        "jacobian": J,
        "within_limits": within,
    }
    print(json.dumps(result))

if __name__ == "__main__":
    main()