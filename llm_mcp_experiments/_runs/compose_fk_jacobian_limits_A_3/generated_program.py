import math, json

L = [0.3, 0.25, 0.15]
q = [0.1, 0.2, 0.3]

# 累积角度
cum = []
s = 0.0
for qi in q:
    s += qi
    cum.append(s)

# 末端位置
x = sum(L[i]*math.cos(cum[i]) for i in range(3))
y = sum(L[i]*math.sin(cum[i]) for i in range(3))

# Jacobian 2x3
J = [[0.0]*3 for _ in range(2)]
for j in range(3):
    dx = -sum(L[i]*math.sin(cum[i]) for i in range(j, 3))
    dy =  sum(L[i]*math.cos(cum[i]) for i in range(j, 3))
    J[0][j] = dx
    J[1][j] = dy

# 关节限位（默认 [-pi, pi]）
limits = [(-math.pi, math.pi)]*3
within = all(lo <= qi <= hi for qi, (lo, hi) in zip(q, limits))

result = {
    "end_effector_position": [x, y],
    "jacobian": J,
    "within_limits": within
}
print(json.dumps(result))