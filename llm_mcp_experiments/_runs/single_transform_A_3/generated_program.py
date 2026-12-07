import json

def is_homogeneous(T):
    if not isinstance(T, list) or len(T) != 4:
        return False, "T must be a 4x4 matrix"
    for row in T:
        if not isinstance(row, list) or len(row) != 4:
            return False, "T must be a 4x4 matrix"
    expected = [0.0, 0.0, 0.0, 1.0]
    last = [float(x) for x in T[3]]
    if last != expected:
        return False, "last row must be [0,0,0,1] (homogeneous matrix)"
    return True, None

def transform_points(T, points):
    ok, reason = is_homogeneous(T)
    if not ok:
        return None, reason
    out = []
    for p in points:
        if not isinstance(p, list) or len(p) != 3:
            return None, "each point must be a 3-vector"
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        # homogeneous multiply
        rx = T[0][0]*x + T[0][1]*y + T[0][2]*z + T[0][3]
        ry = T[1][0]*x + T[1][1]*y + T[1][2]*z + T[1][3]
        rz = T[2][0]*x + T[2][1]*y + T[2][2]*z + T[2][3]
        rw = T[3][0]*x + T[3][1]*y + T[3][2]*z + T[3][3]
        if rw != 0:
            rx, ry, rz = rx/rw, ry/rw, rz/rw
        out.append([float(rx), float(ry), float(rz)])
    return out, None

T = [[0,-1,0,1],[1,0,0,2],[0,0,1,3],[0,0,0,1]]

normal_pts = [[1,0,0],[0,1,0]]
boundary_pts = [[0,0,0]]

normal, err = transform_points(T, normal_pts)
boundary, err2 = transform_points(T, boundary_pts)

T_bad = [[0,-1,0,1],[1,0,0,2],[0,0,1,3],[1,2,3,4]]
_, bad_reason = transform_points(T_bad, [[0,0,0]])

result = {
    "normal": normal,
    "boundary": boundary,
    "invalid": {"accepted": False, "reason": bad_reason}
}
print(json.dumps(result))