import cvxpy as cvx
import numpy as np
import matplotlib.pyplot as plt
import time

targetLHS = np.array([[-1.0, 0.0],
                      [ 0.0,-1.0],
                      [ 1.0, 0.0],
                      [ 0.0, 1.0]])

def square_rhs_from_center(center, side):
    cx, cy = center
    h = side / 2.0
    xmin, xmax = cx - h, cx + h
    ymin, ymax = cy - h, cy + h
    return np.array([-xmin, -ymin, xmax, ymax], dtype=float)

def square_verts_from_center(center, side):
    cx, cy = center
    h = side / 2.0
    xmin, xmax = cx - h, cx + h
    ymin, ymax = cy - h, cy + h
    return np.asarray([[xmin, xmin, xmax, xmax, xmin],
                       [ymin, ymax, ymax, ymin, ymin]], dtype=float)

# ---------- Main solver ----------
def solve_trajectory_case(
    case_name: str,
    obstacles: list,
    N: int = 15,
    max_inp: float = 0.2,
    M: float = 100.0,
    target_center=(10.0, 10.0),
    target_side=1.0,
    use_segment_safe: bool = False,     # Extension 2
    use_variable_arrival: bool = False, # Extension 3
    solver: str = "GLPK_MI",
    verbose: bool = False
):
    """
    obstacles: list of dicts: {"center": (cx, cy), "side": s}
    Segment-safe is Extension 2 which guarantees no segment crossing for squares.
    """

    # --- System matrices ---
    A = np.array([[1.0, 0.0, 1.0, 0.0],
                  [0.0, 1.0, 0.0, 1.0],
                  [0.0, 0.0, 1.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0]])

    B = np.array([[0.5, 0.0],
                  [0.0, 0.5],
                  [1.0, 0.0],
                  [0.0, 1.0]])

    C = np.array([[1.0, 0.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0, 0.0]])

    # --- Target ---
    targetRHS = square_rhs_from_center(target_center, target_side)
    target_verts = square_verts_from_center(target_center, target_side)

    # --- Obstacles precompute ---
    J = len(obstacles)
    obsRHS_list = [square_rhs_from_center(o["center"], o["side"]) for o in obstacles]
    obsVerts_list = [square_verts_from_center(o["center"], o["side"]) for o in obstacles]

    # --- Decision vars ---
    X = cvx.Variable((4, N+1))
    U = cvx.Variable((2, N))

    # Node obstacle binaries: per obstacle, per time step, 4 faces
    b_obs = [cvx.Variable((4, N), boolean=True) for _ in range(J)]

    # Segment-safe binaries: per obstacle, per segment, 4 sides
    s_seg = [cvx.Variable((4, N), boolean=True) for _ in range(J)] if use_segment_safe else None

    # Variable arrival time binaries
    z = cvx.Variable(N, boolean=True) if use_variable_arrival else None

    # --- Constraints ---
    con = []

    # initial condition
    con.append(X[:, 0] == np.array([0.0, 0.0, 0.0, 0.0]))

    # dynamics
    for k in range(N):
        con.append(X[:, k+1] == A @ X[:, k] + B @ U[:, k])

    # input bounds
    con.append(U >= -max_inp)
    con.append(U <=  max_inp)

    # node obstacle avoidance (same logic as in class)
    for j in range(J):
        obsRHS_j = obsRHS_list[j]
        for k in range(N):
            p_node = C @ X[:, k+1]
            con.append(targetLHS @ p_node >= obsRHS_j - M * b_obs[j][:, k])
            con.append(cvx.sum(b_obs[j][:, k]) <= 3)  # forces at least one face inequality active

    # Extension 2: for each segment, choose ONE side and enforce at BOTH endpoints
    if use_segment_safe:
        ones4 = np.ones(4)
        for j in range(J):
            obsRHS_j = obsRHS_list[j]
            for k in range(N):
                p0 = C @ X[:, k]
                p1 = C @ X[:, k+1]
                con.append(cvx.sum(s_seg[j][:, k]) == 1)
                con.append(targetLHS @ p0 >= obsRHS_j  - M * (ones4 - s_seg[j][:, k]))
                con.append(targetLHS @ p1 >= obsRHS_j  - M * (ones4 - s_seg[j][:, k]))

    # target constraints
    if use_variable_arrival:
        con.append(cvx.sum(z) == 1)
        ones4 = np.ones(4)
        for k in range(1, N+1):  # k=1..N
            p_k = C @ X[:, k]
            con.append(targetLHS @ p_k <= targetRHS + M * (1 - z[k-1]) * ones4)
    else:
        con.append(targetLHS @ (C @ X[:, N]) <= targetRHS)

    # objective (fuel)
    obj = cvx.Minimize(cvx.sum([cvx.norm(U[:, k], 1) for k in range(N)]))

    # --- Solve ---
    prob = cvx.Problem(obj, con)
    start = time.time()  # Revision: initialize missing runtime timer.
    prob.solve(solver=solver, verbose=verbose)
    runtime = time.time() - start

    # --- Collect outputs ---
    out = {
        "case": case_name,
        "status": prob.status,
        "fuel": prob.value,
        "runtime_s": runtime,
        "X": None if X.value is None else X.value.T,  # (N+1,4)
        "U": None if U.value is None else U.value.T,  # (N,2)
        "z": None if (not use_variable_arrival or z.value is None) else np.round(z.value).astype(int),
        "obstacles": obstacles,
        "obsVerts_list": obsVerts_list,
        "target_verts": target_verts,
        "N": N
    }

    # chosen arrival step
    if out["z"] is not None:
        idx = np.where(out["z"] == 1)[0]
        out["k_star"] = int(idx[0] + 1) if len(idx) == 1 else None
    else:
        out["k_star"] = None

    return out

# ---------- Plotting ----------
def plot_case(out):
    if out["X"] is None or out["U"] is None:
        print("No solution to plot. Status:", out["status"])
        return

    X = out["X"]
    U = out["U"]
    N = out["N"]

    fig, axs = plt.subplots(1, 3, figsize=(15, 4))

    # ---- (1) Trajectory ----
    axs[0].plot(X[:, 0], X[:, 1], "*-", label="trajectory")
    for verts in out["obsVerts_list"]:
        axs[0].fill(verts[0, :], verts[1, :], "r", alpha=0.3)
    tv = out["target_verts"]
    axs[0].plot(tv[0, :], tv[1, :], "k--", linewidth=1, label="target")
    axs[0].set_xlabel("$x$")
    axs[0].set_ylabel("$y$")
    axs[0].axis("scaled")
    axs[0].legend()
    axs[0].set_title("Trajectory")

    # ---- (2) Velocities ----
    axs[1].plot(np.arange(0, N+1), X[:, 2], "-", label="$v_x$")
    axs[1].plot(np.arange(0, N+1), X[:, 3], "-", label="$v_y$")
    axs[1].set_xlabel("$k$")
    axs[1].set_ylabel("velocity")
    axs[1].legend()
    axs[1].set_title("Velocities")

    # ---- (3) Inputs ----
    axs[2].plot(np.arange(0, N), U[:, 0], "-", label="$u_x$")
    axs[2].plot(np.arange(0, N), U[:, 1], "-", label="$u_y$")
    axs[2].set_xlabel("$k$")
    axs[2].set_ylabel("input")
    axs[2].legend()
    axs[2].set_title("Inputs")

    title = f"{out['case']} | fuel={out['fuel']:.3f}"
    if out["k_star"] is not None:
        title += f", $k^*={out['k_star']}$"
    fig.suptitle(title, fontsize=12)

    plt.tight_layout()
    plt.show()



# Mutiple obstaces (dense/close together)
dense_obstacles = [
    {"center": (4.5, 5.0), "side": 2.6},
    {"center": (7.2, 5.0), "side": 2.6},
    {"center": (5.8, 7.8), "side": 2.2},
    {"center": (8.2, 8.6), "side": 1.6},
]


out_tc1 = solve_trajectory_case(
    case_name="Dense obstacles (segment-collision OFF, fixed terminal)",
    obstacles=dense_obstacles,
    use_segment_safe=True,
    use_variable_arrival=False,
    N=15
)
print(out_tc1["case"], out_tc1["status"], out_tc1["fuel"], "runtime", out_tc1["runtime_s"])
plot_case(out_tc1)


# Multiple obstacles (sparse)
# sparse_obstacles = [
#     {"center": (4.2, 4.5), "side": 2.2},
#     {"center": (7.8, 4.8), "side": 2.2},
#     {"center": (4.8, 8.2), "side": 2.0},
#     {"center": (8.6, 8.6), "side": 1.6},
# ]
sparse_obstacles = [
    {"center": (3.2, 4.5), "side": 2.2},
    {"center": (7.8, 4.8), "side": 2.2},
    {"center": (3.0, 8.2), "side": 2.0},
    {"center": (8.6, 8.6), "side": 1.6},
]

out_tc2 = solve_trajectory_case(
    case_name="Sparse obstacles (segment-collision OFF, fixed terminal)",
    obstacles=sparse_obstacles,
    use_segment_safe=True,
    use_variable_arrival=False,
    N=15
)
print(out_tc2["case"], out_tc2["status"], out_tc2["fuel"], "runtime", out_tc2["runtime_s"])
plot_case(out_tc2)

# Test Case 3
out_tc3 = solve_trajectory_case(
    case_name="Sparse obstacles + variable arrival (early arrival)",
    obstacles=sparse_obstacles,
    N=15,
    target_center=(3.0, 2.0),
    target_side=1.0,
    use_segment_safe=False,
    use_variable_arrival=True,
)

print(out_tc3["case"])
print("status:", out_tc3["status"])
print("fuel:", out_tc3["fuel"])
print("chosen arrival k*:", out_tc3["k_star"])

plot_case(out_tc3)
