import os
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)
os.makedirs("figures", exist_ok=True)

# data
X = np.array([[0, 0],
              [1, 0],
              [0, 1],
              [1, 1]], dtype=float)
y = np.array([0, 1, 1, 0], dtype=float)

# network weights and biases
W1 = np.array([[1, 1],
               [1, 1]], dtype=float)
b1 = np.array([0, -1], dtype=float)
W2 = np.array([[1, -2]], dtype=float)
b3 = 0.0


def relu(z):
    return np.maximum(0, z)


# 2. linear attempt for xor
A = np.hstack([X, np.ones((4, 1))])
rank_A = np.linalg.matrix_rank(A)
rank_Ay = np.linalg.matrix_rank(np.column_stack([A, y]))

print("rank(A):", rank_A)
print("rank([A | y]):", rank_Ay)

w_ls = np.linalg.lstsq(A, y, rcond=None)[0]
fit = A @ w_ls
print("w_ls:", w_ls)
print("fit:", fit)

best_correct = 0
for angle in np.linspace(0, 2 * np.pi, 360):
    direction = np.array([np.cos(angle), np.sin(angle)])
    projections = X @ direction
    for offset in np.linspace(-2, 2, 200):
        preds = (projections > offset).astype(int)
        correct = np.sum(preds == y)
        if correct > best_correct:
            best_correct = correct
print("best line accuracy:", f"{best_correct}/4")


# 3. stacking linear layers is just one
W_eff = W2 @ W1
b_eff = (W2 @ b1 + b3).item()
print("\nW_eff:", W_eff)
print("b_eff:", b_eff)

collapsed = (X @ W_eff.T).ravel() + b_eff
print("collapsed outputs:", collapsed)


# 4. forward pass with relu
def forward(P):
    Z = P @ W1.T + b1
    H = relu(Z)
    out = (H @ W2.T + b3).ravel()
    return Z, H, out


Z_pts, H_pts, out_pts = forward(X)
print("\n x1  x2 |  z1   z2 |  h1   h2 | out | target")
print("-" * 44)
for x_val, z_val, h_val, o_val, t_val in zip(X, Z_pts, H_pts, out_pts, y):
    print(f"  {int(x_val[0])}   {int(x_val[1])} | {z_val[0]:3.0f}  {z_val[1]:3.0f} | "
          f"{h_val[0]:3.0f}  {h_val[1]:3.0f} |  {o_val:2.0f} |   {int(t_val)}")


def plot_points(ax, P):
    ax.scatter(P[y == 0, 0], P[y == 0, 1], color="tab:red", s=90, label="y = 0", zorder=5)
    ax.scatter(P[y == 1, 0], P[y == 1, 1], color="tab:blue", marker="s", s=90, label="y = 1", zorder=5)


# plot 1: network diagram
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.axis("off")
ax.set_xlim(-0.6, 4.6)
ax.set_ylim(-1.6, 1.7)

pos = {
    "x1": (0, 0.7),
    "x2": (0, -0.7),
    "h1": (2, 0.7),
    "h2": (2, -0.7),
    "out": (4, 0.0),
}
edges = [
    ("x1", "h1", W1[0, 0], 0.35, 0.1),
    ("x2", "h1", W1[0, 1], 0.25, 0.1),
    ("x1", "h2", W1[1, 0], 0.25, -0.15),
    ("x2", "h2", W1[1, 1], 0.35, -0.15),
    ("h1", "out", W2[0, 0], 0.5, 0.12),
    ("h2", "out", W2[0, 1], 0.5, -0.18),
]

for a, b, w, t, dy in edges:
    xa, ya = pos[a]
    xb, yb = pos[b]
    color = "tab:blue" if w > 0 else "tab:red"
    ax.plot([xa, xb], [ya, yb], color=color, linewidth=1.8, zorder=1)
    lx = xa + t * (xb - xa)
    ly = ya + t * (yb - ya) + dy
    ax.text(lx, ly, f"{w:g}", ha="center", va="center", fontsize=10, zorder=3)

for name, (px, py) in pos.items():
    ax.scatter(px, py, s=1400, color="white", edgecolor="black", linewidth=1.5, zorder=2)
    ax.text(px, py, name, ha="center", va="center", fontsize=11, zorder=4)

ax.text(2, 1.15, f"bias = {b1[0]:g}", ha="center", fontsize=9)
ax.text(2, -1.2, f"bias = {b1[1]:g}", ha="center", fontsize=9)
ax.text(4, -0.5, f"bias = {b3:g}", ha="center", fontsize=9)

ax.text(0, 1.45, "Input", ha="center", fontsize=11, fontweight="bold")
ax.text(2, 1.45, "Hidden (ReLU)", ha="center", fontsize=11, fontweight="bold")
ax.text(4, 1.45, "Output", ha="center", fontsize=11, fontweight="bold")

ax.set_title("Network diagram")
fig.savefig("figures/network.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# plot 2: linear attempt (no single line separates xor)
fig, ax = plt.subplots(figsize=(6, 5))
xs = np.linspace(-0.5, 1.5, 100)
ax.plot(xs, 0.5 - xs, color="gray", linestyle="-", label="best lines (3/4)")
ax.plot(xs, 1.5 - xs, color="gray", linestyle="--")
ax.plot(xs, xs - 0.5, color="gray", linestyle=":")

plot_points(ax, X)
for pt, label in zip(X, ["(0,0)", "(1,0)", "(0,1)", "(1,1)"]):
    ax.text(pt[0] + 0.06, pt[1] + 0.06, label, fontsize=9)

ax.set_xlim(-0.4, 1.4)
ax.set_ylim(-0.5, 1.45)
ax.set_aspect("equal")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_title("Linear attempt for XOR")
ax.grid(True, linestyle=":", alpha=0.5)
ax.legend(loc="lower left", fontsize=8.5)
fig.savefig("figures/linear_attempt.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# plot 3: collapsed (no relu) vs with relu
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
xs = np.linspace(-0.4, 1.4, 200)

# left: without relu, out = 2 - x1 - x2 >= 0.5  =>  x1 + x2 <= 1.5
ax1.plot(xs, 1.5 - xs, "k--", label="out = 0.5")
ax1.fill_between(xs, -0.75, np.clip(1.5 - xs, -0.75, 1.45),
                 color="tab:blue", alpha=0.15, label="predicts 1 (out >= 0.5)")
plot_points(ax1, X)
for pt, val in zip(X, collapsed):
    ax1.text(pt[0] + 0.06, pt[1] + 0.06, f"out={val:g}", fontsize=9)
ax1.set_xlim(-0.4, 1.4)
ax1.set_ylim(-0.75, 1.45)
ax1.set_aspect("equal")
ax1.set_xlabel("x1")
ax1.set_ylabel("x2")
ax1.set_title("Without ReLU (collapsed: 2 - x1 - x2)")
ax1.grid(True, linestyle=":", alpha=0.5)
ax1.legend(loc="lower left", fontsize=8.5)

# right: with relu, 0.5 <= x1 + x2 <= 1.5
ax2.plot(xs, 0.5 - xs, "k--", label="out = 0.5")
ax2.plot(xs, 1.5 - xs, "k--")
ax2.fill_between(xs, np.clip(0.5 - xs, -0.75, 1.45), np.clip(1.5 - xs, -0.75, 1.45),
                 color="tab:blue", alpha=0.15, label="predicts 1 (out >= 0.5)")
plot_points(ax2, X)
for pt, val in zip(X, out_pts):
    ax2.text(pt[0] + 0.06, pt[1] + 0.06, f"out={val:g}", fontsize=9)
ax2.set_xlim(-0.4, 1.4)
ax2.set_ylim(-0.75, 1.45)
ax2.set_aspect("equal")
ax2.set_xlabel("x1")
ax2.set_ylabel("x2")
ax2.set_title("With ReLU")
ax2.grid(True, linestyle=":", alpha=0.5)
ax2.legend(loc="lower left", fontsize=8.5)

fig.tight_layout()
fig.savefig("figures/collapse.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# plot 4: input space vs hidden space
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))

plot_points(ax1, X)
for pt, label in zip(X, ["(0,0)", "(1,0)", "(0,1)", "(1,1)"]):
    ax1.text(pt[0] + 0.06, pt[1] + 0.06, label, fontsize=9)
ax1.set_xlim(-0.4, 1.4)
ax1.set_ylim(-0.4, 1.4)
ax1.set_aspect("equal")
ax1.set_xlabel("x1")
ax1.set_ylabel("x2")
ax1.set_title("Input space (x1, x2)")
ax1.grid(True, linestyle=":", alpha=0.5)
ax1.legend(loc="upper left", fontsize=8.5)

hs = np.linspace(-0.3, 2.4, 100)
line = (hs - 0.5) / 2.0
ax2.fill_between(hs, -0.4, np.maximum(line, -0.4), color="tab:blue", alpha=0.15)
ax2.plot(hs, line, "k--", label="out = 0.5")
plot_points(ax2, H_pts)

ax2.text(0.06, 0.08, "(0,0)", fontsize=9)
ax2.text(1.0, -0.2, "(1,0) & (0,1)", fontsize=9, ha="center")
ax2.text(2.0, 1.08, "(1,1)", fontsize=9, ha="center")

ax2.set_xlim(-0.3, 2.4)
ax2.set_ylim(-0.4, 1.4)
ax2.set_aspect("equal")
ax2.set_xlabel("h1")
ax2.set_ylabel("h2")
ax2.set_title("Hidden space (h1, h2)")
ax2.grid(True, linestyle=":", alpha=0.5)
ax2.legend(loc="upper left", fontsize=8.5)

fig.tight_layout()
fig.savefig("figures/hidden_space.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# plot 5: decision boundaries in input space
fig, ax = plt.subplots(figsize=(6, 5))
xs = np.linspace(-0.4, 1.4, 200)

ax.plot(xs, 0.5 - xs, "k--", label="Boundaries")
ax.plot(xs, 1.5 - xs, "k--")
ax.fill_between(xs, np.clip(0.5 - xs, -0.75, 1.45), np.clip(1.5 - xs, -0.75, 1.45),
                color="tab:blue", alpha=0.18, label="0.5 <= x1+x2 <= 1.5")

plot_points(ax, X)
for pt, label in zip(X, ["(0,0)", "(1,0)", "(0,1)", "(1,1)"]):
    ax.text(pt[0] + 0.06, pt[1] + 0.06, label, fontsize=9)

ax.set_xlim(-0.4, 1.4)
ax.set_ylim(-0.75, 1.45)
ax.set_aspect("equal")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_title("Decision boundaries in input space")
ax.grid(True, linestyle=":", alpha=0.5)
ax.legend(loc="lower left", fontsize=8.5)
fig.savefig("figures/boundary.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# plot 6: output vs s = x1 + x2
s = np.linspace(-0.5, 2.5, 300)
f = np.maximum(0, s) - 2 * np.maximum(0, s - 1)

fig, ax = plt.subplots(figsize=(7, 5))
ax.axvspan(0.5, 1.5, color="tab:blue", alpha=0.15, label="out >= 0.5")
ax.plot(s, f, color="black", linewidth=2)
ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)

ax.scatter([0, 2], [0, 0], color="tab:red", s=90, zorder=5, label="y = 0")
ax.scatter([1], [1], color="tab:blue", marker="s", s=90, zorder=5, label="y = 1")

ax.text(0, -0.14, "(0,0)", ha="center", fontsize=9)
ax.text(2, -0.14, "(1,1)", ha="center", fontsize=9)
ax.text(1, 1.09, "(1,0) & (0,1)", ha="center", fontsize=9)

ax.set_ylim(-0.3, 1.35)
ax.set_xlabel("s = x1 + x2")
ax.set_ylabel("out")
ax.set_title("Output as a function of s = x1 + x2")
ax.grid(True, linestyle=":", alpha=0.5)
ax.legend(loc="upper right", fontsize=8.5)
fig.savefig("figures/tent.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("\nfigures saved to ./figures")
