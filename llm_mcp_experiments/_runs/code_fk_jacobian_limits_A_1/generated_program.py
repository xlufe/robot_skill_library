import json
import math

def forward_kinematics(q, links):
    """3-DOF planar arm end-effector position."""
    x = y = 0.0
    theta = 0.0
    for qi, li in zip(q, links):
        theta += qi
        x += li * math.cos(theta)
        y += li * math.sin(theta)
    return [x, y]

def jacobian(q, links):
    """3x3 Jacobian of end-effector position w.r.t. joint angles."""
    # For planar arm: J[:, i] = d(p)/d(q_i)
    # = sum_{k>=i} l_k * [-sin(cum_k), cos(cum_k)]^T
    n = len(q)
    cum = []
    t = 0.0
    for qi in q:
        t += qi
        cum.append(t)
    J = [[0.0] * n for _ in range(2)]
    for i in range(n):
        sx = sy = 0.0
        for k in range(i, n):
            sx += links[k] * (-math.sin(cum[k]))
            sy += links[k] * (math.cos(cum[k]))
        J[0][i] = sx
        J[1][i] = sy
    # Pad to 3x3 (third row zeros: planar arm has no z motion)
    J3 = [J[0], J[1], [0.0] * n]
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