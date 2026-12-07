import json
import math

def forward_kinematics(q, L):
    theta = []
    acc = 0.0
    for qi in q:
        acc += qi
        theta.append(acc)
    x = sum(l * math.cos(t) for l, t in zip(L, theta))
    y = sum(l * math.sin(t) for l, t in zip(L, theta))
    return [x, y], theta

def jacobian(q, L):
    _, theta = forward_kinematics(q, L)
    J = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for j in range(3):
        dx = 0.0
        dy = 0.0
        for i in range(j, 3):
            dx -= L[i] * math.sin(theta[i])
            dy += L[i] * math.cos(theta[i])
        J[0][j] = dx
        J[1][j] = dy
    return J

def check_limits(q, lower, upper):
    return all(lo <= qi <= hi for qi, lo, hi in zip(q, lower, upper))

q = [0.1, 0.2, 0.3]
L = [0.3, 0.25, 0.15]
lower = [-math.pi] * 3
upper = [math.pi] * 3

pos, _ = forward_kinematics(q, L)
J = jacobian(q, L)
within = check_limits(q, lower, upper)

result = {
    "end_effector_position": pos,
    "jacobian": J,
    "within_limits": within,
}
print(json.dumps(result))