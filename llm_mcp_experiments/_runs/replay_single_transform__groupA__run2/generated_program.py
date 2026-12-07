import json

def is_homogeneous(T):
    """Check if T is a valid 4x4 homogeneous transformation matrix."""
    if not isinstance(T, list) or len(T) != 4:
        return False, "T must be a 4x4 matrix"
    for row in T:
        if not isinstance(row, list) or len(row) != 4:
            return False, "T must be a 4x4 matrix"
        for v in row:
            if not isinstance(v, (int, float)):
                return False, "T entries must be numeric"
    # Last row must be [0,0,0,1]
    if T[3] != [0, 0, 0, 1]:
        return False, "Last row of T must be [0,0,0,1] (homogeneous matrix)"
    return True, ""

def transform_points(T, points):
    """Apply homogeneous transform T to a list of 3D points."""
    result = []
    for p in points:
        if not isinstance(p, list) or len(p) != 3:
            raise ValueError("Each point must be a 3D vector")
        x, y, z = p
        # Homogeneous coordinate
        vec = [x, y, z, 1.0]
        out = []
        for i in range(3):
            s = sum(T[i][j] * vec[j] for j in range(4))
            out.append(float(s))
        result.append(out)
    return result

# Data
T_normal = [[0, -1, 0, 1],
            [1, 0, 0, 2],
            [0, 0, 1, 3],
            [0, 0, 0, 1]]

points_normal = [[1, 0, 0], [0, 1, 0]]
points_boundary = [[0, 0, 0]]

T_invalid = [[0, -1, 0, 1],
             [1, 0, 0, 2],
             [0, 0, 1, 3],
             [1, 2, 3, 4]]

output = {}

# Normal case
ok, reason = is_homogeneous(T_normal)
if ok:
    output["normal"] = transform_points(T_normal, points_normal)
else:
    output["normal"] = {"accepted": False, "reason": reason}

# Boundary case
ok, reason = is_homogeneous(T_normal)
if ok:
    output["boundary"] = transform_points(T_normal, points_boundary)
else:
    output["boundary"] = {"accepted": False, "reason": reason}

# Invalid case
ok, reason = is_homogeneous(T_invalid)
if ok:
    output["invalid"] = {"accepted": True, "result": transform_points(T_invalid, points_normal)}
else:
    output["invalid"] = {"accepted": False, "reason": reason}

print(json.dumps(output))