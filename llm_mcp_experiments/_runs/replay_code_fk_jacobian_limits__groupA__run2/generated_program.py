import json
import math

def forward_kinematics(q, lengths):
    """3-DOF planar arm end-effector position."""
    x = 0.0
    y = 0.0
    cumulative = 0.0
    for qi, li in zip(q, lengths):
        cumulative += qi
        x += li * math.cos(cumulative)
        y += li * math.sin(cumulative)
    return x, y

def jacobian(q, lengths):
    """3x3 Jacobian of end-effector position w.r.t. joint angles."""
    # For a planar arm, position is sum_i l_i * [cos(sum_{j<=i} q_j), sin(...)]
    # d/dq_k of position = sum_{i>=k} l_i * [-sin(sum_{j<=i} q_j), cos(...)]
    n = len(q)
    J = [[0.0] * n for _ in range(2)]
    cum = [0.0] * n
    s = 0.0
    for i in range(n):
        s += q[i]
        cum[i] = s
    for k in range(n):
        dx = 0.0
        dy = 0.0
        for i in range(k, n):
            dx += lengths[i] * (-math.sin(cum[i]))
            dy += lengths[i] * (math.cos(cum[i]))
        J[0][k] = dx
        J[1][k] = dy
    # Third row: planar arm has no orientation effect on z; use zeros
    J.append([0.0] * n)
    return J

def main():
    q = [0.1, 0.2, 0.3]
    lengths = [0.3, 0.25, 0.15]
    limits = [(-math.pi, math.pi)] * len(q)

    x, y = forward_kinematics(q, lengths)
    J = jacobian(q, lengths)

    within = all(lo <= qi <= hi for qi, (lo, hi) in zip(q, limits))
    clipped = [min(max(qi, lo), hi) for qi, (lo, hi) in zip(q, limits)]

    result = {
        "end_effector_position": [x, y],
        "jacobian": J,
        "within_limits": within,
        "clipped": clipped,
    }
    print(json.dumps(result))

if __name__ == "__main__":
    main()