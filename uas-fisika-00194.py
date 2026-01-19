# A18.2025.00194
# SITI FATIMAH AZZAHRA
# UAS FISIKA - KINEMATIKA

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import FancyArrowPatch, Circle
import matplotlib as mpl

g = 9.81
angle_deg = 50
# v0 = 10.0
v0 = float(input("Masukkan kecepatan awal v0 (m/s): "))
angle = np.deg2rad(angle_deg)
vx0 = v0 * np.cos(angle)
vy0 = v0 * np.sin(angle)

y0 = float(input("Masukkan ketinggian awal y0 (m): "))
x0 = 0.0
dt = 1/60
trail_len = 45
shadow_scale = 0.6

t_flight = (vy0 + np.sqrt(vy0**2 + 2*g*y0)) / g
t_total = t_flight * 1.05
x_max = x0 + vx0 * t_total
y_max = max(y0, (vy0**2) / (2*g)) * 1.4

fig, ax = plt.subplots(figsize=(10,5))
fig.canvas.draw()
ax.set_aspect('equal', adjustable='box')

# ax.set_xlim(0.1 * x_max, 1.05 * x_max)
ax.set_xlim(-0.1 * x_max, 1.05 * x_max)
ax.set_ylim(0, 1.05 * y_max)
# ax.set_aspect('equal', adjustable='box')
ax.axis('off')

ax.text(
    0.98 * x_max,
    0.02 * y_max,
    "UAS FISIKA - KINEMATIKA\nNama: SITI FATIMAH AZZAHRA\nNIM: A18.2025.00194",
    fontsize=10,
    color="#222",
    ha="right",
    va="bottom"
)

ax.set_position([0, 0, 1, 1])

nrows = 256
gradient = np.linspace(-1.0, 0.85, nrows) [:, None]
cmap = mpl.colors.LinearSegmentedColormap.from_list('sky', ['#bfe9ff', '#88d0ff', '#5bb2ff'])
ax.imshow(
  gradient,
  extent=[-0.1 * x_max, 1.05 * x_max, 0, 1.05 * y_max],
  origin='lower',
  aspect='auto',
  cmap=cmap,
  alpha=1.0
)

ground_y = 0.0
ax.fill_between([-0.2 * x_max, 1.2*x_max], -0.1 * y_max, ground_y, color='#3b7a3b', alpha=0.95)

proj = Circle(
    (x0, y0),
    0.75 * max(0.02 * x_max, 0.1),
    facecolor="#c43a3a",
    edgecolor="#4a0000",
    lw = 1.3,
    transform = ax.transData,
)
proj.set_clip_on(False)
ax.add_patch(proj)

shadow = Circle((x0, 0.02 * y_max), 0.18 * max(0.02 * x_max, 0.12), color='black', alpha=0.18)
ax.add_patch(shadow)

vel_arrow = FancyArrowPatch(
    (x0, y0), (x0 * 0.7, y0),
    arrowstyle="-|>",
    mutation_scale=18,
    linewidth = 2.8
)
ax.add_patch(vel_arrow)

speed_text = ax.text(0.02 * x_max, 0.92 * y_max, '', fontsize=12, weight='bold', color='#222')
height_text = ax.text(0.02 * x_max, 0.88 * y_max, '', fontsize=11, weight='bold', color='#222')

trail_scatter = ax.scatter([], [], s=24, alpha=0.9, zorder=5)

ax.text(x0, y0 + 0.08 * y_max, 'launch {:.0f} m/s @{}\u00b0'.format(v0, angle_deg), fontsize=10, color='#333')

positions = []
t = 0.0

def pos_at(t):
  x = x0 + vx0 * t
  y = y0 + vy0 * t - 0.5 * g * t**2
  return x, y

def init():
  trail_scatter.set_offsets(np.empty((0, 2)))
  proj.center = (x0, y0)
  vel_arrow.set_positions((x0, y0), (x0 + 0.5, y0))
  shadow.center = (x0, 0.02 * y_max)
  speed_text.set_text('')
  return proj, trail_scatter, vel_arrow, shadow, speed_text

def update(frame):
  global t, positions
  t = frame * dt
  x, y = pos_at(t)

  if y <= ground_y + 1e-4:
    y = ground_y
  proj.center = (x, y)

  shadow_x = x
  shadow.center = (shadow_x, 0.02 * y_max)
  max_h = max(1e-3, y_max)
  shadow.radius = 0.18 * max(0.02 * x_max, 0.12) * (1 - 0.6 * (y/max_h))
  shadow.set_alpha(0.18 * (1 - 0.4 * (y/max_h)))

  vx = vx0
  vy = vy0 - g * t
  v_display_scale = 0.12 * x_max / v0
  arrow_dx = vx * v_display_scale
  arrow_dy = vy * v_display_scale
  vel_arrow.set_positions((x, y), (x + arrow_dx, y + arrow_dy))
  vel_arrow.set_color('#ff6f61' if vy >= 0 else '#3b3bff')

  speed = np.hypot(vx, vy)
  speed_text.set_text('speed : {:.1f} m/s'.format(speed))
  height_text.set_text('height : {:.2f} m'.format(y))

  positions.append((x,y))
  if len(positions) > trail_len:
    positions = positions[-trail_len:]

  if positions:
    offsets = np.array(positions)
    alphas = np.linspace(0.15, 1.0, len(offsets))
    sizes = np.linspace(18, 5, len(offsets))
    trail_scatter.set_offsets(offsets)
    trail_scatter.set_sizes(sizes)

    base_rgb = np.array(mpl.colors.to_rgb('#ffd166'))

    cmap_vals = np.zeros((len(offsets), 4))
    for i in range(len(offsets)):
        cmap_vals[i, :3] = base_rgb
        cmap_vals[i, 3] = alphas[i] * 0.95

    trail_scatter.set_facecolors(cmap_vals)

  else:
    trail_scatter.set_offsets(np.empty((0, 2)))

  return proj, trail_scatter, vel_arrow, shadow, speed_text, height_text

frames = int((t_total + 1.0) / dt)

anim = FuncAnimation(fig, update, frames=frames, init_func=init, interval=dt*1000, blit=False)

# plt.tight_layout()
plt.show()