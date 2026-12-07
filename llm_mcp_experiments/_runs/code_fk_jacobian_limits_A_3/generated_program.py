import json
import math

def forward_kinematics(q, links):
    """3-DOF planar arm end-effector position."""
    x = 0.0
    y = 0.0
    theta = 0.0
    for qi, li in zip(q, links):
        theta += qi
        x += li * math.cos(theta)
        y += li * math.sin(theta)
    return [x, y]

def jacobian(q, links):
    """3x3 Jacobian of end-effector position w.r.t. joint angles."""
    # End effector position:
    # x = sum_i l_i cos(sum_{k<=i} q_k)
    # y = sum_i l_i sin(sum_{k<=i} q_k)
    # d x / d q_j = -sum_{i>=j} l_i sin(sum_{k<=i} q_k)
    # d y / d q_j =  sum_{i>=j} l_i cos(sum_{k<=i} q_k)
    n = len(q)
    J = [[0.0] * n for _ in range(2)]
    # cumulative angles
    cum = []
    theta = 0.0
    for qi in q:
        theta += qi
        cum.append(theta)
    for j in range(n):
        dx = 0.0
        dy = 0.0
        for i in range(j, n):
            dx += -links[i] * math.sin(cum[i])
            dy += links[i] * math.cos(cum[i])
        J[0][j] = dx
        J[1][j] = dy
    # Pad to 3x3 with a zero row (planar arm: no z translation)
    J3 = [J[0], J[1], [0.0, 0.0, 0.0]]
    return J3

def main():
    q = [0.1, 0.2, 0.3]
    links = [0.3, 0.25, 0.15]
    limits = [(-math.pi, math.pi)] * len(q)

    pos = forward_kinematics(q, links)
    J = jacobian(q, links)

    within = all(lo <= qi <= hi for qi, (lo, hi) in zip(q, limits))
    clipped = [min(max(qi, lo), hi) for qi, (lo, hi) in zip(q, limits)]

    result = {
        "end_effector_position": pos,
        "jacobian": J,
        "within_limits": within,
        "clipped": clipped,
    }
    print(json.dumps(result))

if __name__ == "__main__":
    main()