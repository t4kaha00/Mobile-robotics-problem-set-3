"""Supplied map, geometry and IR-SIM support for PS3.

Nothing in this module implements an assessed planner or controller.  It
supplies the known map of the warehouse, coordinate conversions, a continuous
collision checker, plotting helpers and a closed-loop IR-SIM runner that calls
the controller written in the notebook.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


SEED = 7
DT = 0.10                      # IR-SIM step time [s]; must match the YAML files
WORLD_SIZE = 10.0              # square world [m]
WORLD_FILE = Path(__file__).with_name("ps3_world.yaml")
UNMAPPED_WORLD_FILE = Path(__file__).with_name("ps3_world_unmapped.yaml")

START_POSE = np.array([1.0, 1.0, np.pi / 2.0])   # [x, y, theta]
GOAL_XY = np.array([9.0, 9.0])
GOAL_TOLERANCE = 0.25          # [m]

# Robot limits; identical to the ``robot`` block of both YAML files.
ROBOT_RADIUS = 0.20            # [m]
V_MAX = 0.8                    # [m/s]
V_MIN = -0.2                   # [m/s]
OMEGA_MAX = 1.5                # [rad/s]
ACC_V = 1.0                    # linear acceleration limit [m/s^2]
ACC_OMEGA = 3.0                # angular acceleration limit [rad/s^2]

# Reference path used by Questions 2B-II and 3B, so that these parts do not
# depend on a correct Question 1B or 2B-I implementation.  It is a shortcut-
# smoothed cost-map A* path on the 0.35 m C-space of the known map (0.5 m
# shortcut margin, minimum clearance 0.51 m, length 22.19 m).
REFERENCE_PATH = np.array([
    [1.00, 1.00],
    [2.45, 7.85],
    [4.45, 6.65],
    [6.25, 2.05],
    [7.65, 3.25],
    [7.45, 5.35],
    [9.00, 9.00],
])


# ----------------------------------------------------------------------------
# Known map
# ----------------------------------------------------------------------------
def _rectangles_from_yaml(path):
    """Return the axis-aligned rectangles of a PS3 world file.

    Each rectangle is ``(xmin, xmax, ymin, ymax)`` in metres.
    """
    import yaml

    with open(path, "r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    rectangles = []
    for obstacle in config.get("obstacle", []):
        shape = obstacle["shape"]
        if shape["name"] != "rectangle" or abs(float(obstacle["state"][2])) > 1e-12:
            raise ValueError("PS3 maps support axis-aligned rectangles only.")
        cx, cy = float(obstacle["state"][0]), float(obstacle["state"][1])
        half_x, half_y = 0.5 * float(shape["length"]), 0.5 * float(shape["width"])
        rectangles.append((cx - half_x, cx + half_x, cy - half_y, cy + half_y))
    return rectangles


KNOWN_RECTANGLES = _rectangles_from_yaml(WORLD_FILE)


def unmapped_rectangles():
    """Return the rectangles present in the unmapped world but not in the map."""
    known = {tuple(np.round(r, 6)) for r in KNOWN_RECTANGLES}
    return [r for r in _rectangles_from_yaml(UNMAPPED_WORLD_FILE)
            if tuple(np.round(r, 6)) not in known]


def build_occupancy_grid(resolution=0.10, rectangles=None):
    """Return the known binary occupancy grid: 1 occupied, 0 free.

    Row ``r`` covers ``y`` in ``[r*res, (r+1)*res)`` and column ``c`` covers
    ``x`` in ``[c*res, (c+1)*res)``; the lower-left map corner is ``(0, 0)``.
    A cell is occupied when it overlaps an obstacle rectangle.
    """
    rectangles = KNOWN_RECTANGLES if rectangles is None else rectangles
    n = int(round(WORLD_SIZE / resolution))
    edges = np.arange(n + 1) * resolution
    lo, hi = edges[:-1], edges[1:]
    grid = np.zeros((n, n), dtype=np.uint8)
    eps = 1e-9
    for xmin, xmax, ymin, ymax in rectangles:
        cols = (hi > xmin + eps) & (lo < xmax - eps)
        rows = (hi > ymin + eps) & (lo < ymax - eps)
        grid[np.ix_(rows, cols)] = 1
    return grid


def world_to_grid(xy, resolution=0.10):
    """Convert ``(x, y)`` in metres to the grid cell ``(row, col)``."""
    x, y = float(xy[0]), float(xy[1])
    return int(np.floor(y / resolution)), int(np.floor(x / resolution))


def grid_to_world(cell, resolution=0.10):
    """Convert a grid cell ``(row, col)`` to its centre ``(x, y)`` in metres."""
    row, col = int(cell[0]), int(cell[1])
    return np.array([(col + 0.5) * resolution, (row + 0.5) * resolution])


def path_cells_to_world(path, resolution=0.10):
    """Convert a list of grid cells to an ``(N, 2)`` array of cell centres."""
    return np.array([grid_to_world(cell, resolution) for cell in path]).reshape(-1, 2)


def distance_field(grid, resolution=0.10):
    """Return each cell's metric distance to the nearest occupied cell centre."""
    occupied = np.argwhere(grid > 0).astype(float)
    cells = np.indices(grid.shape).reshape(2, -1).T.astype(float)
    out = np.empty(len(cells))
    block = 400
    for start in range(0, len(cells), block):
        part = cells[start:start + block]
        d2 = ((part[:, None, :] - occupied[None, :, :]) ** 2).sum(axis=2)
        out[start:start + block] = np.sqrt(d2.min(axis=1)) * resolution
    return out.reshape(grid.shape)


# ----------------------------------------------------------------------------
# Continuous geometry (used by RRT, smoothing and the result checks)
# ----------------------------------------------------------------------------
def clearance(xy, rectangles=None):
    """Return the distance from point ``xy`` to the nearest obstacle rectangle."""
    rectangles = KNOWN_RECTANGLES if rectangles is None else rectangles
    x, y = float(xy[0]), float(xy[1])
    best = np.inf
    for xmin, xmax, ymin, ymax in rectangles:
        dx = max(xmin - x, 0.0, x - xmax)
        dy = max(ymin - y, 0.0, y - ymax)
        best = min(best, float(np.hypot(dx, dy)))
    return best


def point_is_free(xy, margin=0.35, rectangles=None):
    """Return True when a disc of radius ``margin`` at ``xy`` is collision-free.

    This is a test in the configuration space: the obstacles are grown by the
    inflation radius and the robot is treated as a point.
    """
    x, y = float(xy[0]), float(xy[1])
    if not (margin <= x <= WORLD_SIZE - margin and margin <= y <= WORLD_SIZE - margin):
        return False
    return clearance((x, y), rectangles) > margin


def segment_is_free(a, b, margin=0.35, spacing=0.02, rectangles=None):
    """Return True when every sampled point of the segment ``a -> b`` is free."""
    a = np.asarray(a, dtype=float).reshape(2)
    b = np.asarray(b, dtype=float).reshape(2)
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / spacing)) + 1)
    return all(point_is_free(a + t * (b - a), margin, rectangles)
               for t in np.linspace(0.0, 1.0, n))


def path_length(points):
    """Return the length of a polyline ``(N, 2)`` in metres."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def path_min_clearance(points, spacing=0.02, rectangles=None):
    """Return the smallest obstacle clearance along a polyline."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    best = np.inf
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / spacing)) + 1)
        for t in np.linspace(0.0, 1.0, n):
            best = min(best, clearance(a + t * (b - a), rectangles))
    return best


def cross_track_errors(positions, path):
    """Distance from every executed position to the nearest point of ``path``."""
    positions = np.asarray(positions, dtype=float).reshape(-1, 2)
    path = np.asarray(path, dtype=float).reshape(-1, 2)
    a, b = path[:-1], path[1:]
    ab = b - a
    denom = np.maximum((ab ** 2).sum(axis=1), 1e-12)
    errors = np.empty(len(positions))
    for k, p in enumerate(positions):
        t = np.clip(((p - a) * ab).sum(axis=1) / denom, 0.0, 1.0)
        closest = a + t[:, None] * ab
        errors[k] = np.linalg.norm(closest - p, axis=1).min()
    return errors


def lidar_points_world(pose, ranges, angles, range_max):
    """Return the world coordinates of the valid (non-maximum-range) LiDAR hits."""
    ranges = np.asarray(ranges, dtype=float).reshape(-1)
    angles = np.asarray(angles, dtype=float).reshape(-1)
    valid = np.isfinite(ranges) & (ranges < range_max - 1e-6)
    r, a = ranges[valid], angles[valid] + pose[2]
    return np.column_stack([pose[0] + r * np.cos(a), pose[1] + r * np.sin(a)])


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------
def draw_world(ax, rectangles=None, unmapped=None, show_start_goal=True):
    """Draw the obstacle rectangles, start and goal on a Matplotlib axis."""
    from matplotlib.patches import Rectangle

    rectangles = KNOWN_RECTANGLES if rectangles is None else rectangles
    for i, (xmin, xmax, ymin, ymax) in enumerate(rectangles):
        ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                               facecolor="0.35", edgecolor="0.15",
                               label="known obstacle" if i == 0 else None))
    for i, (xmin, xmax, ymin, ymax) in enumerate(unmapped or []):
        ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                               facecolor="tab:red", edgecolor="darkred", alpha=0.75,
                               label="unmapped obstacle" if i == 0 else None))
    if show_start_goal:
        ax.plot(*START_POSE[:2], "o", color="tab:green", markersize=9, label="start")
        ax.plot(*GOAL_XY, "*", color="gold", markeredgecolor="black",
                markersize=15, label="goal")
    ax.set_xlim(0.0, WORLD_SIZE)
    ax.set_ylim(0.0, WORLD_SIZE)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


def draw_grid(ax, grid, resolution=0.10, cmap="Greys", alpha=1.0, **kwargs):
    """Draw a grid (rows are y) in world coordinates."""
    n_rows, n_cols = grid.shape
    return ax.imshow(grid, origin="lower", cmap=cmap, alpha=alpha,
                     extent=[0.0, n_cols * resolution, 0.0, n_rows * resolution],
                     interpolation="nearest", **kwargs)


# ----------------------------------------------------------------------------
# Closed-loop IR-SIM runner
# ----------------------------------------------------------------------------
def _scan_arrays(scan):
    ranges = np.asarray(scan["ranges"], dtype=float).reshape(-1).copy()
    angles = float(scan["angle_min"]) + float(scan["angle_increment"]) * np.arange(len(ranges))
    return ranges, angles


class _KinematicFallback:
    """Minimal stand-in for IR-SIM, used only when IR-SIM cannot be imported.

    It integrates the unicycle model with the YAML velocity and acceleration
    limits and ray-casts a 2-D LiDAR against the rectangles of the world file.
    The numbers differ slightly from IR-SIM, but every assessed function can
    be exercised.
    """

    def __init__(self, world_file):
        import yaml

        with open(world_file, "r", encoding="utf-8") as stream:
            robot = yaml.safe_load(stream)["robot"][0]
        lidar = robot["sensors"][0]
        self.rectangles = _rectangles_from_yaml(world_file)
        self.state = np.asarray(robot["state"], dtype=float)[:3].copy()
        self.velocity = np.zeros(2)
        self.radius = float(robot["shape"]["radius"])
        self.v_limits = (float(robot["vel_min"][0]), float(robot["vel_max"][0]))
        self.w_limits = (float(robot["vel_min"][1]), float(robot["vel_max"][1]))
        self.acc = np.asarray(robot["acce"], dtype=float)
        n = int(lidar["number"])
        half = 0.5 * float(lidar["angle_range"])
        self.angles = np.linspace(-half, half, n)
        self.range_max = float(lidar["range_max"])
        self.collision = False

    def scan(self):
        x, y, th = self.state
        ranges = np.full(len(self.angles), self.range_max)
        for k, a in enumerate(self.angles):
            dx, dy = np.cos(th + a), np.sin(th + a)
            for xmin, xmax, ymin, ymax in self.rectangles:
                t_lo, t_hi = 0.0, self.range_max
                for p, d, lo, hi in ((x, dx, xmin, xmax), (y, dy, ymin, ymax)):
                    if abs(d) < 1e-12:
                        if not lo <= p <= hi:
                            t_lo, t_hi = 1.0, 0.0
                            break
                        continue
                    t1, t2 = sorted(((lo - p) / d, (hi - p) / d))
                    t_lo, t_hi = max(t_lo, t1), min(t_hi, t2)
                if t_lo <= t_hi:
                    ranges[k] = min(ranges[k], t_lo)
        return ranges

    def step(self, command):
        command = np.asarray(command, dtype=float).reshape(2)
        dv = np.clip(command - self.velocity, -self.acc * DT, self.acc * DT)
        v = np.clip(self.velocity[0] + dv[0], *self.v_limits)
        w = np.clip(self.velocity[1] + dv[1], *self.w_limits)
        self.velocity = np.array([v, w])
        x, y, th = self.state
        self.state = np.array([x + v * DT * np.cos(th), y + v * DT * np.sin(th),
                               (th + w * DT + np.pi) % (2.0 * np.pi) - np.pi])
        self.collision = clearance(self.state[:2], self.rectangles) < self.radius


class _IrsimAdapter:
    """Uniform interface around one IR-SIM environment."""

    def __init__(self, world_file, seed):
        import irsim

        if getattr(irsim, "__version__", None) != "2.11.0":
            raise RuntimeError("This assignment was tested with IR-SIM 2.11.0.")
        self.env = irsim.make(str(world_file), display=False, seed=seed, log_level="ERROR")
        scan = self.env.get_lidar_scan()
        self.range_max = float(scan["range_max"])
        _, self.angles = _scan_arrays(scan)

    @property
    def state(self):
        return np.asarray(self.env.get_robot_state(), dtype=float).reshape(-1)[:3].copy()

    @property
    def velocity(self):
        return np.asarray(self.env.robot.velocity, dtype=float).reshape(-1)[:2].copy()

    @property
    def collision(self):
        return bool(self.env.robot.collision)

    def scan(self):
        return _scan_arrays(self.env.get_lidar_scan())[0]

    def step(self, command):
        self.env.step(np.asarray(command, dtype=float).reshape(2, 1))

    def close(self):
        figure = getattr(getattr(self.env, "_env_plot", None), "fig", None)
        self.env.end(ending_time=0)
        if figure is not None:
            import matplotlib.pyplot as plt

            plt.close(figure)


def run_closed_loop(controller, world_file=WORLD_FILE, max_time=90.0, seed=SEED,
                    goal_xy=GOAL_XY, goal_tolerance=GOAL_TOLERANCE, keep_scans_every=5,
                    use_irsim=True):
    """Run ``controller`` in IR-SIM until the goal, a collision or ``max_time``.

    ``controller(pose, velocity, ranges, angles, t)`` is called once per
    simulation step and must return ``(v, omega)``.  ``pose`` is the true
    robot pose ``[x, y, theta]``, ``velocity`` the current ``[v, omega]``,
    ``ranges``/``angles`` the LiDAR scan in the robot frame and ``t`` the time
    in seconds.  The controller may raise ``StopIteration`` to end the run.

    If IR-SIM cannot be started (or ``use_irsim=False``), a minimal kinematic
    fallback simulator is used instead and ``result["source"]`` says so.

    Returns a dictionary with the pose history, the commanded and executed
    velocities, the minimum LiDAR range per step and the run outcome.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    previous_backend = matplotlib.get_backend()
    sim = None
    source = "IR-SIM 2.11.0"
    poses, commands, executed, min_ranges, times = [], [], [], [], []
    kept_scans = []
    collision = arrived = False
    stopped_by_controller = False
    try:
        try:
            if not use_irsim:
                raise RuntimeError("IR-SIM disabled by the caller.")
            sim = _IrsimAdapter(world_file, seed)
        except Exception as exc:
            print(f"IR-SIM unavailable ({exc!r}); using the kinematic fallback simulator.")
            sim = _KinematicFallback(world_file)
            source = "kinematic fallback simulator"
        range_max, angles = sim.range_max, sim.angles
        velocity = np.zeros(2)
        n_steps = int(round(max_time / DT))
        for k in range(n_steps):
            t = k * DT
            pose = sim.state
            ranges = sim.scan()
            poses.append(pose)
            times.append(t)
            min_ranges.append(float(np.min(ranges)))
            if keep_scans_every and k % keep_scans_every == 0:
                kept_scans.append((k, ranges.copy()))
            if np.linalg.norm(pose[:2] - np.asarray(goal_xy)) <= goal_tolerance:
                arrived = True
                break
            try:
                command = np.asarray(controller(pose, velocity.copy(), ranges, angles, t),
                                     dtype=float).reshape(2)
            except StopIteration:
                stopped_by_controller = True
                break
            commands.append(command.copy())
            sim.step(command)
            velocity = sim.velocity
            executed.append(velocity.copy())
            if sim.collision:
                collision = True
                poses.append(sim.state)
                times.append((k + 1) * DT)
                break
    finally:
        if isinstance(sim, _IrsimAdapter):
            sim.close()
        try:
            plt.switch_backend(previous_backend)
        except Exception:
            matplotlib.use(previous_backend, force=True)

    return {
        "time": np.asarray(times),
        "poses": np.asarray(poses).reshape(-1, 3),
        "commands": np.asarray(commands).reshape(-1, 2),
        "executed_velocity": np.asarray(executed).reshape(-1, 2),
        "min_lidar_range": np.asarray(min_ranges),
        "lidar_angles": angles,
        "lidar_range_max": range_max,
        "kept_scans": kept_scans,
        "arrived": arrived,
        "collision": collision,
        "stopped_by_controller": stopped_by_controller,
        "world_file": str(world_file),
        "source": source,
    }


def summarize_run(name, run, reference_path=None):
    """Print the outcome metrics of one closed-loop run."""
    poses = run["poses"]
    travelled = path_length(poses[:, :2]) if len(poses) else 0.0
    print(f"{name}  [{run.get('source', 'IR-SIM')}]:")
    print(f"  arrived={run['arrived']}  collision={run['collision']}  "
          f"time={run['time'][-1] if len(run['time']) else 0.0:.1f} s  "
          f"distance travelled={travelled:.2f} m")
    if len(poses):
        print(f"  final distance to goal = {np.linalg.norm(poses[-1, :2] - GOAL_XY):.3f} m, "
              f"minimum LiDAR range = {run['min_lidar_range'].min():.3f} m")
    if reference_path is not None and len(poses):
        errors = cross_track_errors(poses[:, :2], reference_path)
        print(f"  cross-track error: RMS={np.sqrt(np.mean(errors ** 2)):.3f} m, "
              f"max={errors.max():.3f} m")
