import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)
torch.manual_seed(2)
os.makedirs("mod_figures", exist_ok=True)

# 4x4 grid with y = (x1 + x2) mod 2
xs_grid, ys_grid = np.meshgrid([0, 1, 2, 3], [0, 1, 2, 3])
X_np = np.column_stack([xs_grid.ravel(), ys_grid.ravel()]).astype(np.float32)
y_np = ((X_np[:, 0] + X_np[:, 1]) % 2).astype(np.float32)

X_t = torch.tensor(X_np)
y_t = torch.tensor(y_np).unsqueeze(1)


class ModNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 10)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(10, 2)
        self.fc3 = nn.Linear(2, 1)

    def forward(self, x):
        z1 = self.fc1(x)
        h1 = self.relu(z1)
        u = self.fc2(h1)
        out = self.fc3(u)
        return out, h1, u


model = ModNet()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

for epoch in range(4000):
    opt.zero_grad()
    out, _, _ = model(X_t)
    loss = loss_fn(out, y_t)
    loss.backward()
    opt.step()
    if (epoch + 1) % 500 == 0:
        print(f"epoch {epoch + 1}: loss = {loss.item():.5f}")

with torch.no_grad():
    out_t, h1_t, u_t = model(X_t)
    out_np = out_t.numpy().ravel()
    h1_np = h1_t.numpy()
    u_np = u_t.numpy()
    acc = np.sum((out_np >= 0.5) == y_np)

print(f"accuracy: {acc}/{len(y_np)}")
print("\n x1  x2 |   u1     u2  |  out  | target")
print("-" * 42)
for x_val, u_val, o_val, t_val in zip(X_np, u_np, out_np, y_np):
    print(f"  {int(x_val[0])}   {int(x_val[1])} | {u_val[0]:5.2f}  {u_val[1]:5.2f} | {o_val:5.2f} |   {int(t_val)}")

# evaluate over dense grid for plotting
g = np.linspace(-0.4, 3.9, 150)
G1, G2 = np.meshgrid(g, g)
grid_np = np.column_stack([G1.ravel(), G2.ravel()]).astype(np.float32)

with torch.no_grad():
    grid_out, grid_h1, grid_u = model(torch.tensor(grid_np))
    grid_h1 = grid_h1.numpy()
    grid_u = grid_u.numpy()
    grid_out = grid_out.numpy().reshape(G1.shape)


# figure 1: architecture + every neuron (2d shading + hidden space coordinates)
fig = plt.figure(figsize=(16, 14))
gs = fig.add_gridspec(6, 6, height_ratios=[2.0, 1, 1, 1, 1, 1],
                      width_ratios=[1, 1, 1, 1, 1, 1], hspace=0.55, wspace=0.35)

ax_arch = fig.add_subplot(gs[0, :])
ax_arch.axis("off")
ax_arch.set_xlim(-0.5, 4.5)
ax_arch.set_ylim(-1.3, 1.3)

a_in = [(0.0, 0.45), (0.0, -0.45)]
a_h1 = [(1.5, yp) for yp in np.linspace(1.05, -1.05, 10)]
a_u = [(3.0, 0.45), (3.0, -0.45)]
a_out = [(4.0, 0.0)]

for p1 in a_in:
    for p2 in a_h1:
        ax_arch.plot([p1[0], p2[0]], [p1[1], p2[1]], color="tab:blue", alpha=0.35, linewidth=0.9, zorder=1)
for p1 in a_h1:
    for p2 in a_u:
        ax_arch.plot([p1[0], p2[0]], [p1[1], p2[1]], color="gray", alpha=0.35, linewidth=0.9, zorder=1)
for p1 in a_u:
    ax_arch.plot([p1[0], a_out[0][0]], [p1[1], a_out[0][1]], color="tab:red", linewidth=1.6, zorder=1)

for pos, lbl in zip(a_in, ["x1", "x2"]):
    ax_arch.scatter(pos[0], pos[1], s=520, color="white", edgecolor="black", linewidth=1.3, zorder=3)
    ax_arch.text(pos[0], pos[1], lbl, ha="center", va="center", fontsize=9, zorder=4)
for i, pos in enumerate(a_h1):
    ax_arch.scatter(pos[0], pos[1], s=250, color="white", edgecolor="black", linewidth=1.0, zorder=3)
    ax_arch.text(pos[0], pos[1], f"h{i + 1}", ha="center", va="center", fontsize=7.5, zorder=4)
for pos, lbl in zip(a_u, ["u1", "u2"]):
    ax_arch.scatter(pos[0], pos[1], s=520, color="white", edgecolor="black", linewidth=1.3, zorder=3)
    ax_arch.text(pos[0], pos[1], lbl, ha="center", va="center", fontsize=9, zorder=4)
ax_arch.scatter(a_out[0][0], a_out[0][1], s=520, color="white", edgecolor="black", linewidth=1.3, zorder=3)
ax_arch.text(a_out[0][0], a_out[0][1], "out", ha="center", va="center", fontsize=9, zorder=4)
ax_arch.set_title("ModNet (2 -> 10 -> 2 -> 1): shading & hidden-space coordinates", fontsize=13)


def draw_neuron_pair(row, col_pair, grid_vals, pt_vals, title, cmap="Blues"):
    c_left = col_pair * 2
    c_right = c_left + 1

    ax_map = fig.add_subplot(gs[row, c_left])
    ax_map.contourf(G1, G2, grid_vals, levels=12, cmap=cmap, alpha=0.85)
    ax_map.scatter(X_np[y_np == 0, 0], X_np[y_np == 0, 1], color="tab:red", s=22, zorder=5)
    ax_map.scatter(X_np[y_np == 1, 0], X_np[y_np == 1, 1], color="tab:blue", marker="s", s=22, zorder=5)
    ax_map.set_xlim(-0.4, 3.4)
    ax_map.set_ylim(-0.4, 3.4)
    ax_map.set_aspect("equal")
    ax_map.set_xticks([0, 1, 2, 3])
    ax_map.set_yticks([0, 1, 2, 3])
    ax_map.tick_params(labelsize=7)
    ax_map.set_title(f"{title} (map)", fontsize=9)

    ax_coord = fig.add_subplot(gs[row, c_right])
    ax_coord.axvline(0, color="gray", linestyle=":", linewidth=0.9)
    ax_coord.scatter(pt_vals[y_np == 0], np.zeros(int(np.sum(y_np == 0))),
                     color="tab:red", s=26, zorder=5)
    ax_coord.scatter(pt_vals[y_np == 1], np.ones(int(np.sum(y_np == 1))),
                     color="tab:blue", marker="s", s=26, zorder=5)
    ax_coord.set_ylim(-0.5, 1.5)
    ax_coord.set_yticks([0, 1])
    ax_coord.set_yticklabels(["y=0", "y=1"], fontsize=7)
    ax_coord.tick_params(axis="x", labelsize=7)
    ax_coord.grid(True, axis="x", linestyle=":", alpha=0.4)
    ax_coord.set_title(f"{title} (coords)", fontsize=9)


draw_neuron_pair(1, 0, G1, X_np[:, 0], "x1")
draw_neuron_pair(2, 0, G2, X_np[:, 1], "x2")
draw_neuron_pair(3, 0, grid_u[:, 0].reshape(G1.shape), u_np[:, 0], "u1", cmap="coolwarm_r")
draw_neuron_pair(4, 0, grid_u[:, 1].reshape(G1.shape), u_np[:, 1], "u2", cmap="coolwarm_r")
draw_neuron_pair(5, 0, grid_out, out_np, "out", cmap="coolwarm_r")

for i in range(5):
    draw_neuron_pair(i + 1, 1, grid_h1[:, i].reshape(G1.shape), h1_np[:, i], f"h{i + 1}")
    draw_neuron_pair(i + 1, 2, grid_h1[:, i + 5].reshape(G1.shape), h1_np[:, i + 5], f"h{i + 6}")

fig.savefig("mod_figures/layer1_neurons.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# figure 2: final network output and decision regions
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))

im = ax1.contourf(G1, G2, grid_out, levels=20, cmap="coolwarm_r", alpha=0.85)
fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
ax1.scatter(X_np[y_np == 0, 0], X_np[y_np == 0, 1], color="tab:red", s=80, label="y = 0", zorder=5)
ax1.scatter(X_np[y_np == 1, 0], X_np[y_np == 1, 1], color="tab:blue", marker="s", s=80, label="y = 1", zorder=5)
ax1.set_xlim(-0.4, 3.4)
ax1.set_ylim(-0.4, 3.9)
ax1.set_aspect("equal")
ax1.set_xlabel("x1")
ax1.set_ylabel("x2")
ax1.set_title("Network output surface")
ax1.grid(True, linestyle=":", alpha=0.4)

ax2.contourf(G1, G2, grid_out >= 0.5, levels=[-0.5, 0.5, 1.5],
             colors=["tab:red", "tab:blue"], alpha=0.18)
ax2.contour(G1, G2, grid_out, levels=[0.5], colors="black", linestyles="--", linewidths=1.5)
ax2.scatter(X_np[y_np == 0, 0], X_np[y_np == 0, 1], color="tab:red", s=80, label="y = 0", zorder=5)
ax2.scatter(X_np[y_np == 1, 0], X_np[y_np == 1, 1], color="tab:blue", marker="s", s=80, label="y = 1", zorder=5)
ax2.set_xlim(-0.4, 3.4)
ax2.set_ylim(-0.4, 3.9)
ax2.set_aspect("equal")
ax2.set_xlabel("x1")
ax2.set_ylabel("x2")
ax2.set_title("Decision regions (out >= 0.5)")
ax2.grid(True, linestyle=":", alpha=0.4)
ax2.legend(loc="upper right", fontsize=8.5)

fig.tight_layout()
fig.savefig("mod_figures/decision_regions.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("\nsaved layer1_neurons.png and decision_regions.png to ./mod_figures")
