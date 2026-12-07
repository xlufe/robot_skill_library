import json
import math

def is_homogeneous(T):
    """Check if T is a valid 4x4 homogeneous transformation matrix."""
    if not isinstance(T, list) or len(T) != 4:
        return False, "T must be a 4x4 matrix"
    for row in T:
        if not isinstance(row, list) or len(row) != 4:
            return False, "T must be a 4x4 matrix"
        for v in row:
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                return False, "T entries must be numbers"
    # Last row must be [0,0,0,1]
    if [float(x) for x in T[3]] != [0.0, 0.0, 0.0, 1.0]:
        return False, "Last row of T must be [0,0,0,1] (non-homogeneous matrix)"
    # Rotation part should be orthonormal (optional but good)
    R = [[float(T[i][j]) for j in range(3)] for i in range(3)]
    # Check R^T R = I
    for i in range(3):
        for j in range(3):
            s = sum(R[k][i] * R[k][j] for k in range(3))
            expected = 1.0 if i == j else 0.0
            if abs(s - expected) > 1e-6:
                return False, "Rotation part is not orthonormal"
    # Check determinant = 1
    det = (R[0][0]*(R[1][1]*R[2][2]-R[1][2]*R[2][1])
           - R[0][1]*(R[1][0]*R[2][2]-R[1][2]*R[2][0])
           + R[0][2]*(R[1][0]*R[2][1]-R[1][1]*R[2][0]))
    if abs(det - 1.0) > 1e-6:
        return False, "Rotation determinant must be 1"
    return True, ""

def transform_points(T, points):
    """Apply homogeneous transform T to a list of 3D points."""
    result = []
    for p in points:
        if not isinstance(p, list) or len(p) != 3:
            raise ValueError("Each point must be a 3-element list")
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        # Homogeneous coordinates [x, y, z, 1]
        hx = T[0][0]*x + T[0][1]*y + T[0][2]*z + T[0][3]
        hy = T[1][0]*x + T[1][1]*y + T[1][2]*z + T[1][3]
        hz = T[2][0]*x + T[2][1]*y + T[2][2]*z + T[2][3]
        hw = T[3][0]*x + T[3][1]*y + T[3][2]*z + T[3][3]
        if abs(hw) < 1e-12:
            raise ValueError("Homogeneous coordinate w is zero")
        result.append([hx/hw, hy/hw, hz/hw])
    return result

def process(T, points):
    ok, reason = is_homogeneous(T)
    if not ok:
        return {"accepted": False, "reason": reason}
    try:
        return transform_points(T, points)
    except Exception as e:
        return {"accepted": False, "reason": str(e)}

# Normal case
T_normal = [[0,-1,0,1],[1,0,0,2],[0,0,1,3],[0,0,0,1]]
points_normal = [[1,0,0],[0,1,0]]
normal_result = process(T_normal, points_normal)

# Boundary case
points_boundary = [[0,0,0]]
boundary_result = process(T_normal, points_boundary)

# Invalid case
T_invalid = [[0,-1,0,1],[1,0,0,2],[0,0,1,3],[1,2,3,4]]
invalid_result = process(T_invalid, points_normal)

output = {
    "normal": normal_result,
    "boundary": boundary_result,
    "invalid": invalid_result
}

print(json.dumps(output))