import os
import re
import signal
import socket
import subprocess
import time
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np
import quaternion
import yaml

# ROS2 related imports
from builtin_interfaces.msg import Time
from sensor_msgs.msg import PointCloud2, PointField

if TYPE_CHECKING:
    import rclpy.qos


def quat_rotate_inverse(q: np.quaternion, v: np.array):
    """q must be numpy-quaternion object in w, x, y, z order
    NOTE: non-batchwise version
    """
    q_inv = q.conjugate()
    return quaternion.rotate_vectors(q_inv, v)


def quat_to_tan_norm(quat: np.quaternion) -> np.array:
    """Convert axis-angle representation to tangent-normal representation.
    Args:
        quat must be numpy-quaternion object in w, x, y, z order
    Returns:
        np.array: Tangent-normal vector with shape (6,).
    """
    # represents a rotation using the tangent and normal vectors
    ref_tan = np.zeros(3)
    ref_tan[0] = 1
    tan = quaternion.rotate_vectors(quat, ref_tan)

    ref_norm = np.zeros(3)
    ref_norm[-1] = 1
    norm = quaternion.rotate_vectors(quat, ref_norm)

    tan_norm = np.concatenate([tan, norm], axis=-1)  # shape (6,)
    return tan_norm


TANNORM_PROTOTYPE = np.array(
    [
        [1.0, 0.0, 0.0],  # tangent vector
        [0.0, 0.0, 1.0],  # normal vector
    ]
)  # shape (2, 3)


def quat_to_tan_norm_batch(quats: np.ndarray) -> np.ndarray:
    """Convert a batch of quaternions to tangent-normal representation.

    Args:
        quats: A batch of quaternions in (N, 4) shape, where N is the batch size.

    Returns:
        A batch of tangent-normal vectors in (N, 6) shape.
    """

    if not quats.dtype == quaternion.quaternion:
        quats = quaternion.from_float_array(quats)

    tannorm = quaternion.rotate_vectors(quats, TANNORM_PROTOTYPE)  # (N, 2, 3)
    tannorm = tannorm.reshape(len(quats), 6)
    return tannorm


def normalize_quat(quat: np.quaternion) -> np.quaternion:
    """Normalize the quaternion.

    Args:
        quat: The orientation in (w, x, y, z). Not Batched.

    Returns:
        A normalized quaternion, with w > 0.
    """
    quat = quat / np.linalg.norm(quaternion.as_float_array(quat), axis=-1).clip(min=1e-6)
    quat = quat * np.sign(quaternion.as_float_array(quat)[..., 0])
    return quat


def inv_quat(quat: np.quaternion) -> np.quaternion:
    quat_norm = np.linalg.norm(quaternion.as_float_array(quat)).clip(min=1e-6)
    return quat.conjugate() / (quat_norm**2)


def yaw_quat(quat: np.quaternion) -> np.quaternion:
    """Extract the yaw component of a quaternion.

    Args:
        quat: The orientation in (w, x, y, z). Not Batched.

    Returns:
        A quaternion with only yaw component.
    """
    qw = quat.w
    qx = quat.x
    qy = quat.y
    qz = quat.z
    # NOTE: arctan2 is used instead of atan2 because numpy 1.24.4 does not have atan2.
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    quat_yaw = np.zeros(4)
    quat_yaw[3] = np.sin(yaw / 2)
    quat_yaw[0] = np.cos(yaw / 2)
    return normalize_quat(quaternion.as_quat_array(quat_yaw))


def quat_slerp_batch(
    q1: np.ndarray,
    q2: np.ndarray,
    tau: np.ndarray,
) -> np.ndarray:
    """Slerp between two quaternions.
    Args:
        q1: The first quaternions in (N, 4) shape.
        q2: The second quaternions in (N, 4) shape.
        tau: The interpolation factors in (N,) shape.
    Returns:
        The slerped quaternions in (N, 4) shape.
    """
    # ensure the input is in the right shape
    assert q1.shape[-1] == 4, "The quaternion must be in (w, x, y, z) format."
    assert q2.shape[-1] == 4, "The quaternion must be in (w, x, y, z) format."
    assert tau.shape == q1.shape[:-1], "The batch size must be the same for all inputs."
    assert q1.shape[0] == q2.shape[0] == tau.shape[0], "The batch size must be the same for all inputs."
    assert (tau >= 0).all() and (tau <= 1).all(), "The interpolation factor must be in (0, 1) range."

    # if the dot product is negative, flip the quaternion
    dot_product = np.sum(q1 * q2, axis=-1, keepdims=True).clip(-1, 1)  # shape (N, 1)
    q2 = np.where(dot_product < 0, -q2, q2)
    dot_product = np.where(dot_product < 0, -dot_product, dot_product)

    # calculate the angle between the two quaternions
    theta = np.arccos(dot_product)
    sin_theta = np.sin(theta)
    q_too_similar = (dot_product > (1 - 1e-9)) | (np.abs(theta) < (1e-9))

    # avoid division by zero
    sin_theta = np.where(np.abs(sin_theta) < 1e-9, np.ones_like(sin_theta), sin_theta)

    # calculate the interpolation factor
    s1 = np.sin((1 - tau)[:, None] * theta) / sin_theta
    s2 = np.sin(tau[:, None] * theta) / sin_theta

    # calculate the interpolated quaternion
    interpolated_quat = (s1 * q1 + s2 * q2) * (~q_too_similar) + q_too_similar * q1
    interpolated_quat = interpolated_quat / np.linalg.norm(interpolated_quat, axis=-1, keepdims=True).clip(
        min=1e-6
    )  # shape (N, 4)

    return interpolated_quat


class CircularBuffer:
    """A circular buffer with fixed length and filled with a default value."""

    def __init__(self, length: int):
        self._buffer: np.ndarray | None = None
        self._length = length
        self._num_pushes = 0  # in case of reset or the buffer is not full, this will be less than length

    def append(self, value: float):
        """Append a value to the buffer, if the buffer is full, the oldest value will be removed."""
        if self._buffer is None:
            self._buffer = np.zeros((self._length,) + tuple(value.shape), dtype=np.float32)
        if self._num_pushes == 0:
            self._buffer[:] = value
        else:
            self._buffer = np.roll(self._buffer, -1, axis=0)
            self._buffer[-1] = value
        self._num_pushes += 1

    @property
    def buffer(self):
        return self._buffer

    def reset(self):
        if self._buffer is None:
            return
        self._buffer[:] = 0.0
        self._num_pushes = 0


def _depth_to_ros_pointcloud_msg(
    depth: np.ndarray,
    frame_id: str,
    vfov_deg: float = 58.0,
    stamp: Optional[Time] = None,
) -> PointCloud2:
    """Convert depth image to ROS PointCloud2 message.
    Typically, do not call this function directly. Call from the camera ros_node instead.

    Args:
        depth: The depth image in (height, width) shape.
        frame_id: The frame_id of the pointcloud.
        vfov_deg: The vertical field of view in degrees.
    Returns:
        The ROS PointCloud2 message, where +x becomes where the depth camera is looking at.

    NOTE:
        The ROS PointCloud2 message is in the frame of the depth camera.
        +x becomes where the depth camera is looking at, +y becomes left, +z becomes up.
        This is different from the conventional camera frame.
    """
    height, width = depth.shape
    vfov_rad = np.deg2rad(vfov_deg)
    f = (height / 2.0) / np.tan(vfov_rad / 2.0)  # focal length in pixels (assuming fy = f)

    # Assuming square pixels, fx = fy = f, cx = width/2, cy = height/2
    cx = width / 2.0
    cy = height / 2.0

    # Create grid of pixel coordinates
    u, v = np.meshgrid(np.arange(width), np.arange(height))

    depth = depth.astype(np.float32)
    x = (u - cx) * depth / f
    y = (v - cy) * depth / f
    z = depth

    # Stack to (H*W, 3)
    points = np.stack((x, y, z), axis=-1).reshape(-1, 3)

    # Filter invalid points (depth == 0)
    valid = (z > 0).flatten()
    points = points[valid]

    # Apply 90-degree rotation around +Y axis: new_x = z, new_y = y, new_z = -x
    rotated_points = np.empty_like(points)
    rotated_points[:, 0] = points[:, 2]  # new_x = old_z
    rotated_points[:, 1] = points[:, 1]  # new_y = old_y
    rotated_points[:, 2] = -points[:, 0]  # new_z = -old_x

    # Apply additional -90 degree rotation around +X axis: final_x = rotated_x, final_y = rotated_z, final_z = -rotated_y
    final_points = np.empty_like(rotated_points)
    final_points[:, 0] = rotated_points[:, 0]
    final_points[:, 1] = rotated_points[:, 2]
    final_points[:, 2] = -rotated_points[:, 1]

    # Create PointCloud2
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = len(final_points)
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12  # 3 floats * 4 bytes
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True
    msg.data = final_points.astype(np.float32).tobytes()

    return msg


# ---------------------------------------------------------------------------
# Deployment logging utilities
# ---------------------------------------------------------------------------


def make_deployment_log_dir(run_name: str) -> str:
    """Create and return a unique timestamped deployment log directory.

    Returns ``<repo_root>/deployment_logs/<YYYYMMDDHHMM>_<run_name>/`` (appending
    ``_<n>`` if a directory with that name already exists).
    """
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    timestamp = datetime.now().strftime("%Y%m%d%H%M")
    base = os.path.join(repo_root, "deployment_logs", f"{timestamp}_{run_name}")
    suffix = 0
    while True:
        path = base if suffix == 0 else f"{base}_{suffix}"
        try:
            os.makedirs(path, exist_ok=False)
            return path
        except FileExistsError:
            suffix += 1


def log_git_repo_status(log_dir: str, repo_dir: str) -> None:
    """Write git commit, branch, status, and diff of *repo_dir* to a file in *log_dir*."""
    repo_name = os.path.basename(os.path.abspath(repo_dir))
    out_path = os.path.join(log_dir, f"git_status_{repo_name}.txt")
    sections: list[str] = []
    git = ["git", "-C", repo_dir, "--no-optional-locks"]
    commands = [
        ("commit", [*git, "rev-parse", "HEAD"]),
        ("branch", [*git, "branch", "--show-current"]),
        ("status", [*git, "status", "--short"]),
        ("diff", [*git, "diff", "HEAD"]),
    ]
    for label, cmd in commands:
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=10,
                encoding="utf-8",
                errors="replace",
            )
            body = result.stdout.strip()
            if result.returncode != 0:
                err = result.stderr.strip()
                suffix = f"[exit {result.returncode}: {err}]" if err else f"[exit {result.returncode}]"
                body = f"{body}\n{suffix}" if body else suffix
            sections.append(f"=== {label} ===\n{body}\n")
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            sections.append(f"=== {label} ===\n[error: {e}]\n")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(sections))


def _read_proc_stat_cpu_times() -> dict[str, tuple[int, ...]]:
    """Snapshot per-CPU time counters from ``/proc/stat``.

    Returns ``{"cpu": (user, nice, system, idle, iowait, irq, softirq, steal, ...), "cpu0": ...}``.
    Fields are keyed exactly as the kernel prints them; trailing zero-padding is kept so
    callers can index positionally.
    """
    counters: dict[str, tuple[int, ...]] = {}
    with open("/proc/stat", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("cpu"):
                break
            parts = line.split()
            name = parts[0]
            try:
                counters[name] = tuple(int(value) for value in parts[1:])
            except ValueError:
                continue
    return counters


def _proc_cpu_utilization(window_s: float = 0.15) -> dict | None:
    """Sampled CPU utilization from a ``/proc/stat`` delta over *window_s* seconds."""
    try:
        first = _read_proc_stat_cpu_times()
        if not first:
            return None
        time.sleep(window_s)
        second = _read_proc_stat_cpu_times()
    except Exception:
        return None

    def split_times(before: tuple[int, ...], after: tuple[int, ...]) -> dict | None:
        deltas = [max(0, b - a) for a, b in zip(before, after)]
        if len(deltas) < 4:
            return None
        idle = deltas[3]
        iowait = deltas[4] if len(deltas) > 4 else 0
        total = sum(deltas)
        if total <= 0:
            return None
        return {
            "utilization_pct": round(100.0 * (total - idle - iowait) / total, 2),
            "iowait_pct": round(100.0 * iowait / total, 2),
        }

    overall = split_times(first.get("cpu", ()), second.get("cpu", ())) if "cpu" in first else None
    per_core: dict[str, float] = {}
    for name in sorted(first, key=lambda n: (n != "cpu", n)):
        if name == "cpu":
            continue
        split = split_times(first[name], second.get(name, first[name]))
        if split is not None:
            per_core[name] = split["utilization_pct"]
    result: dict = {"window_ms": int(window_s * 1000)}
    if overall is not None:
        result["cpu_utilization_pct"] = overall["utilization_pct"]
        result["iowait_pct"] = overall["iowait_pct"]
    if per_core:
        result["per_core_utilization_pct"] = per_core
    return result


def _sched_priority_for(pid: int) -> int | None:
    """Best-effort ``SCHED_*`` priority from ``/proc/<pid>/stat`` field 18 (no ``/`` ambiguity here)."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            stat = f.read()
    except Exception:
        return None
    # The comm field may contain spaces/parentheses; split after the final ')'.
    try:
        tail = stat[stat.rfind(")") + 2 :].split()
        return int(tail[16])
    except (ValueError, IndexError):
        return None


def _sched_names() -> dict[int, str]:
    """Map ``SCHED_*`` policy constants to readable names (Linux values)."""
    return {
        0: "SCHED_OTHER",
        1: "SCHED_FIFO",
        2: "SCHED_RR",
        3: "SCHED_BATCH",
        5: "SCHED_IDLE",
        6: "SCHED_DEADLINE",
    }


def _shortest_range(cpus: Sequence[int]) -> list[int] | int | str:
    """Render a CPU list as the shortest ``start``/``end`` form for readability in YAML."""
    ordered = sorted({int(c) for c in cpus})
    if not ordered:
        return []
    if ordered == list(range(ordered[0], ordered[-1] + 1)):
        if len(ordered) == 1:
            return ordered[0]
        return f"{ordered[0]}-{ordered[-1]}"
    return ordered


def _process_sched_info(pid: int) -> dict:
    """Scheduler placement of one process; every probe is independently optional."""
    info: dict = {"pid": int(pid)}
    try:
        with open(f"/proc/{pid}/comm", encoding="utf-8") as f:
            info["comm"] = f.read().strip()
    except Exception:
        pass
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            raw = f.read()
        cmdline = raw.replace(b"\0", b" ").decode("utf-8", "replace").strip()
        if cmdline:
            info["cmdline"] = cmdline[:200]
    except Exception:
        pass
    affinity = None
    if pid == os.getpid():
        try:
            affinity = sorted(os.sched_getaffinity(0))
        except Exception:
            affinity = None
    else:
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("Cpus_allowed_list:"):
                        spec = line.split(":", 1)[1].strip()
                        cpus: list[int] = []
                        for chunk in spec.split(","):
                            chunk = chunk.strip()
                            if not chunk:
                                continue
                            if "-" in chunk:
                                lo, hi = chunk.split("-", 1)
                                cpus.extend(range(int(lo), int(hi) + 1))
                            else:
                                cpus.append(int(chunk))
                        affinity = sorted(cpus)
                        break
        except Exception:
            affinity = None
    if affinity is not None:
        info["cpu_affinity"] = _shortest_range(affinity)
    try:
        policy = os.sched_getscheduler(pid)
        names = _sched_names()
        info["sched_policy"] = names.get(policy, str(policy))
    except Exception:
        pass
    try:
        info["sched_priority"] = int(os.sched_getparam(pid).sched_priority)
    except Exception:
        priority = _sched_priority_for(pid)
        if priority is not None:
            info["sched_priority"] = priority
    if pid == os.getpid():
        try:
            info["nice"] = int(os.nice(0))
        except Exception:
            pass
    return info


def _companion_processes(keywords: Sequence[str]) -> list[dict]:
    """Best-effort scan of ``/proc`` for running processes whose cmdline matches *keywords*.

    *keywords* are matched against the executable basename (or Python script/module name) so a
    viewer that merely opens a rosbag file (e.g. ``foxglove-studio .../rosbag_0.mcap``) is not
    mistaken for the recorder itself.
    """
    found: list[dict] = []
    own_pid = os.getpid()
    try:
        entries = [name for name in os.listdir("/proc") if name.isdigit()]
    except Exception:
        return found
    for entry in entries:
        pid = int(entry)
        if pid == own_pid:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                raw = f.read()
        except Exception:
            continue
        if not raw:
            continue
        argv = raw.rstrip(b"\0").split(b"\0") if raw.strip(b"\0") else []
        if not argv:
            continue
        launcher = os.path.basename(argv[0].decode("utf-8", "replace"))
        arg_idx = 1
        if launcher.startswith("python") and len(argv) > 1:
            # Python processes launch a script or module, so the interesting name is the argument.
            # ``python -c ...`` has no script path, so the interpreter name is kept.
            if argv[1] == b"-c":
                launcher = ""
                arg_idx = len(argv)
            elif argv[1] in (b"-m", b"-u", b"-O"):
                launcher = argv[2].decode("utf-8", "replace") if len(argv) > 2 else ""
                arg_idx = 3
            else:
                launcher = argv[1].decode("utf-8", "replace")
                arg_idx = 2
        needle = os.path.basename(launcher).lower()
        if needle == "ros2" and argv[arg_idx : arg_idx + 2] == [b"bag", b"record"]:
            needle = "rosbag"
        matched = [keyword for keyword in keywords if keyword in needle]
        if not matched:
            continue
        try:
            info = _process_sched_info(pid)
        except Exception:
            continue
        info["matched"] = matched[0]
        found.append(info)
    found.sort(key=lambda item: item.get("pid", 0))
    return found


def _kernel_cmdline_params() -> dict:
    """Extract ``isolcpus`` / ``nohz_full`` / ``rcu_nocbs`` from ``/proc/cmdline`` when present."""
    params: dict = {}
    try:
        with open("/proc/cmdline", encoding="utf-8") as f:
            tokens = f.read().split()
    except Exception:
        return params
    for key in ("isolcpus", "nohz_full", "rcu_nocbs"):
        for token in tokens:
            if token.startswith(f"{key}="):
                params[key] = token.split("=", 1)[1]
                break
    return params


def _nvpmodel_info() -> str | None:
    """Best-effort ``nvpmodel -q`` output; ``None`` when unavailable or too slow."""
    try:
        result = subprocess.run(
            ["nvpmodel", "-q"],
            capture_output=True,
            text=True,
            timeout=0.5,
            encoding="utf-8",
            errors="replace",
        )
    except Exception:
        return None
    output = (result.stdout or "").strip() or (result.stderr or "").strip()
    return output or None


def collect_compute_load_info(companion_keywords: Sequence[str] | None = None) -> dict:
    """Describe CPU load and CPU assignment at startup for ``deployment_info.yaml``.

    Every probe is individually guarded so this never raises and never blocks the deployment.
    Bounded to roughly 200 ms by the ``/proc/stat`` sampling window plus a 0.5 s cap on
    ``nvpmodel`` (which is skipped entirely when the binary is absent).
    """
    if companion_keywords is None:
        companion_keywords = ("rosbag",)
    info: dict = {}

    try:
        info["load_avg_1m_5m_15m"] = [round(float(v), 3) for v in os.getloadavg()]
    except Exception:
        pass
    try:
        info["cpu_count"] = os.cpu_count()
    except Exception:
        pass

    try:
        utilization = _proc_cpu_utilization()
    except Exception:
        utilization = None
    if utilization:
        info.update(utilization)

    try:
        process_info = _process_sched_info(os.getpid())
        info["process_cpu_assignment"] = process_info
    except Exception:
        pass

    try:
        companions = _companion_processes(companion_keywords)
        if companions:
            info["companion_processes"] = companions
    except Exception:
        pass

    try:
        info["kernel_release"] = os.uname().release
    except Exception:
        pass
    try:
        cmdline_params = _kernel_cmdline_params()
        if cmdline_params:
            info["kernel_cmdline"] = cmdline_params
    except Exception:
        pass
    try:
        nvpmodel = _nvpmodel_info()
        if nvpmodel:
            info["nvpmodel"] = nvpmodel
    except Exception:
        pass

    return info


def get_mac_address() -> str | None:
    """Return the host MAC address as ``aa:bb:cc:dd:ee:ff``, or ``None`` if unavailable."""
    try:
        node = uuid.getnode()
    except Exception:
        return None
    # Reject the random fallback address (multicast bit set in the first octet).
    if (node >> 40) & 0x01:
        return None
    return ":".join(f"{(node >> shift) & 0xFF:02x}" for shift in range(40, -1, -8))


def log_deployment_info(log_dir: str, **info) -> None:
    """Write deployment metadata as YAML to ``<log_dir>/deployment_info.yaml``.

    ``robot_host_name``, ``robot_mac_address``, and ``compute_load_info`` (CPU load,
    per-core utilization, CPU affinity and scheduler policy of this process and of
    companion processes such as ``rosbag``) are appended automatically so every caller
    records them without extra plumbing. ``info`` may supply any of these keys to
    override the automatic probe.
    """
    out_path = os.path.join(log_dir, "deployment_info.yaml")
    if "robot_host_name" not in info:
        try:
            info["robot_host_name"] = socket.gethostname()
        except Exception as e:  # never block a deployment on a diagnostic
            info["robot_host_name"] = f"probe failed: {e}"
    if "robot_mac_address" not in info:
        mac = get_mac_address()
        if mac is not None:
            info["robot_mac_address"] = mac
    if "compute_load_info" not in info:
        try:
            info["compute_load_info"] = collect_compute_load_info()
        except Exception as e:  # never block a deployment on a diagnostic
            info["compute_load_info"] = {"error": f"probe failed: {e}"}
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.dump(info, f, default_flow_style=False, sort_keys=False)


def _qos_profile_to_dict(qos) -> dict:
    """Convert an ``rclpy.qos.QoSProfile`` to the YAML dict format used by ``ros2 bag record``."""
    return {
        "reliability": qos.reliability.name.lower(),
        "durability": qos.durability.name.lower(),
        "history": qos.history.name.lower(),
        "depth": qos.depth,
    }


class RosbagRecorderGroup:
    """Own isolated recorders and distinguish writer shutdown from CLI teardown."""

    def __init__(self, processes: list[subprocess.Popen], output_dirs: list[str], log_paths: list[str]):
        self.processes = processes
        self.output_dirs = output_dirs
        self.log_paths = log_paths
        self._stop_requested = False

    @staticmethod
    def _signal(process: subprocess.Popen, signum: int) -> None:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signum)
            except ProcessLookupError:
                pass

    def _writer_closed(self, index: int) -> bool:
        # Humble prints this *after* writer->close(). Metadata or a stable file size
        # alone cannot prove that the recorder's in-memory cache has been drained.
        try:
            with open(self.log_paths[index], "rb") as log:
                log.seek(0, os.SEEK_END)
                log.seek(max(0, log.tell() - 65536))
                if b"[rosbag2_recorder]: Recording stopped" not in log.read():
                    return False
            with open(os.path.join(self.output_dirs[index], "metadata.yaml"), encoding="utf-8") as file:
                metadata = yaml.safe_load(file)["rosbag2_bagfile_information"]
            paths = metadata["relative_file_paths"]
            if metadata["storage_identifier"] != "mcap" or not paths:
                return False
            for path in paths:
                with open(os.path.join(self.output_dirs[index], path), "rb") as file:
                    file.seek(-8, os.SEEK_END)
                    if file.read() != b"\x89MCAP0\r\n":
                        return False
            return True
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
            return False

    def terminate(self) -> None:
        if self._stop_requested:
            return
        self._stop_requested = True
        for process in self.processes:
            self._signal(process, signal.SIGINT)

    def wait(self, timeout: float = 300, *, teardown_timeout: float = 10, progress=print) -> None:
        """Bound the caller's wait without killing a writer that might still be flushing.

        Only a confirmed closed writer permits TERM/KILL of a stuck CLI. On timeout,
        unconfirmed recorders remain alive in their own sessions and sources are kept.
        """
        started = time.monotonic()
        next_report = started
        closed_at = {}
        term_at = {}
        forced_signals = {}
        while True:
            pending = [i for i, process in enumerate(self.processes) if process.poll() is None]
            if not pending:
                break
            now = time.monotonic()
            for i in pending:
                process = self.processes[i]
                name = os.path.basename(self.output_dirs[i])
                if self._stop_requested and i not in closed_at and self._writer_closed(i):
                    closed_at[i] = now
                    progress(f"{name}: writer closed; waiting for recorder PID {process.pid} to exit")
                if i in closed_at and now - closed_at[i] >= teardown_timeout and i not in term_at:
                    progress(f"{name}: writer closed but CLI teardown stalled; sending SIGTERM to PID {process.pid}")
                    self._signal(process, signal.SIGTERM)
                    term_at[i] = now
                    forced_signals[i] = signal.SIGTERM
                elif i in term_at and now - term_at[i] >= 5 and forced_signals[i] != signal.SIGKILL:
                    progress(f"{name}: closed writer confirmed; reaping stuck CLI PID {process.pid} with SIGKILL")
                    self._signal(process, signal.SIGKILL)
                    forced_signals[i] = signal.SIGKILL
            if now - started >= timeout:
                remaining = [
                    f"{os.path.basename(self.output_dirs[i])} PID={self.processes[i].pid} log={self.log_paths[i]}"
                    for i in pending
                    if self.processes[i].poll() is None
                ]
                if remaining:
                    raise TimeoutError(
                        f"Recorder shutdown exceeded {timeout}s: {'; '.join(remaining)}. "
                        "Unconfirmed writers were NOT killed; source bags kept, final bag not created."
                    )
            if now >= next_report:
                progress(
                    f"Waiting for recorders ({now - started:.0f}s): "
                    + ", ".join(
                        f"{os.path.basename(self.output_dirs[i])} PID={self.processes[i].pid} "
                        f"({'writer closed' if i in closed_at else 'flush not yet confirmed'})"
                        for i in pending
                    )
                )
                next_report = now + 5
            time.sleep(0.1)
        statuses = [process.returncode for process in self.processes]
        if any(
            status != 0
            and not (status in (-signal.SIGINT, -signal.SIGTERM, -signal.SIGKILL) and self._writer_closed(i))
            for i, status in enumerate(statuses)
        ):
            raise RuntimeError(f"Rosbag recorder exit codes: {statuses}; source bags must be kept")

    def poll(self):
        statuses = [process.poll() for process in self.processes]
        if any(status is None for status in statuses):
            return None
        return next((status for status in statuses if status != 0), 0)


def merge_rosbag_recordings(
    bag_dir: str, source_names: Sequence[str], output_name: str, *, use_header_time: bool = False, progress=print
) -> None:
    """Merge MCAP bags and verify every topic's count and serialized data before publishing the result.

    With use_header_time, standard sensor messages and dynamic TF use their existing acquisition
    stamps as the playback timeline. Their clocks must already agree. Message payloads are unchanged;
    static TF is placed at the beginning, and other message types retain their receipt times.
    Failures leave source bags and any partial output intact. Memory holds one message per source
    bag, per-topic counts/digests, and static TF messages, rather than the full sensor recording.
    """
    import hashlib
    import heapq
    import struct

    from rclpy.serialization import deserialize_message
    from rosbag2_py import (
        ConverterOptions,
        SequentialReader,
        SequentialWriter,
        StorageOptions,
    )
    from tf2_msgs.msg import TFMessage

    output_dir = os.path.join(bag_dir, output_name)
    temporary_dir = output_dir + ".partial"
    for path in (output_dir, temporary_dir):
        if os.path.exists(path):
            raise FileExistsError(f"Refusing to overwrite existing bag: {path}")

    header_types = {
        "sensor_msgs/msg/PointCloud2",
        "sensor_msgs/msg/Image",
        "sensor_msgs/msg/CompressedImage",
        "sensor_msgs/msg/CameraInfo",
        "sensor_msgs/msg/Imu",
        "sensor_msgs/msg/JointState",
        "sensor_msgs/msg/Joy",
        "nav_msgs/msg/Odometry",
    }

    def acquisition_time(topic, data, received_time):
        message_type = topic_metadata[topic].type
        if message_type in header_types:
            # These CDR messages all begin with Header; avoid deserializing large clouds/images.
            sec, nanosec = struct.unpack_from("<iI" if data[1] & 1 else ">iI", data, 4)
            stamp = sec * 1_000_000_000 + nanosec
        elif message_type == "tf2_msgs/msg/TFMessage" and not topic.endswith("/tf_static"):
            transforms = deserialize_message(data, TFMessage).transforms
            stamp = max(
                (tf.header.stamp.sec * 1_000_000_000 + tf.header.stamp.nanosec for tf in transforms),
                default=received_time,
            )
        else:
            return received_time
        if stamp <= 0:
            raise ValueError(f"Missing acquisition timestamp on {topic}")
        return stamp

    def update_digest(digests, topic, timestamp, data):
        digest = hashlib.sha256()
        digest.update(timestamp.to_bytes(8, "little", signed=True))
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
        # Capture-time ordering can reorder messages from different publishers of one TF topic.
        # Count plus the sum of SHA-256 hashes verifies the same timestamp/payload multiset.
        digests[topic] = (digests[topic] + int.from_bytes(digest.digest(), "little")) % (1 << 256)

    readers = []
    topic_metadata = {}
    expected_counts = {}
    written_counts = {}
    written_digests = {}
    static_messages = []
    first_timestamp = None
    heap = []
    for source_name in source_names:
        reader = SequentialReader()
        reader.open(
            StorageOptions(uri=os.path.join(bag_dir, source_name), storage_id="mcap"),
            ConverterOptions("", ""),
        )
        reader_index = len(readers)
        readers.append(reader)
        source_metadata = reader.get_metadata()
        for entry in source_metadata.topics_with_message_count:
            metadata = entry.topic_metadata
            if metadata.name in topic_metadata:
                raise ValueError(f"Duplicate topic while merging rosbag recordings: {metadata.name}")
            topic_metadata[metadata.name] = metadata
            expected_counts[metadata.name] = entry.message_count
            written_counts[metadata.name] = 0
            written_digests[metadata.name] = 0
        if reader.has_next():
            topic, data, timestamp = reader.read_next()
            heapq.heappush(heap, (timestamp, reader_index, topic, data))

    total = sum(expected_counts.values())
    processed = 0
    next_report = time.monotonic() + 5
    timeline = "acquisition" if use_header_time else "receipt"
    progress(f"Merging {len(readers)} source bags: {total} messages, {timeline}-time playback")
    writer = SequentialWriter()
    writer.open(
        StorageOptions(uri=temporary_dir, storage_id="mcap"),
        ConverterOptions("", ""),
    )
    try:
        for metadata in topic_metadata.values():
            writer.create_topic(metadata)
        while heap:
            timestamp, reader_index, topic, data = heapq.heappop(heap)
            if use_header_time:
                timestamp = acquisition_time(topic, data, timestamp)
            first_timestamp = timestamp if first_timestamp is None else min(first_timestamp, timestamp)
            if (
                use_header_time
                and topic.endswith("/tf_static")
                and topic_metadata[topic].type == "tf2_msgs/msg/TFMessage"
            ):
                static_messages.append((topic, data))
            else:
                writer.write(topic, data, timestamp)
                update_digest(written_digests, topic, timestamp, data)
            written_counts[topic] += 1
            processed += 1
            if time.monotonic() >= next_report:
                progress(f"Merging rosbag: {processed}/{total} messages")
                next_report = time.monotonic() + 5
            reader = readers[reader_index]
            if reader.has_next():
                next_topic, next_data, next_timestamp = reader.read_next()
                heapq.heappush(heap, (next_timestamp, reader_index, next_topic, next_data))
        # Latched TF may have hours-old header stamps. Make it available from the first sample.
        # MCAP indexes order playback by log time even when writes arrive out of order.
        for topic, data in static_messages:
            writer.write(topic, data, first_timestamp)
            update_digest(written_digests, topic, first_timestamp, data)
    finally:
        progress("Closing merged writer and writing metadata...")
        writer.close()

    if written_counts != expected_counts:
        raise RuntimeError(f"Source bag count mismatch: expected {expected_counts}, read {written_counts}")

    # Reopen the closed output: a successful write alone is not enough to discard the sources.
    progress(f"Verifying merged rosbag: counts, timestamps and payloads for {total} messages")
    processed = 0
    next_report = time.monotonic() + 5
    merged_reader = SequentialReader()
    merged_reader.open(StorageOptions(uri=temporary_dir, storage_id="mcap"), ConverterOptions("", ""))
    merged_metadata = {metadata.name: metadata for metadata in merged_reader.get_all_topics_and_types()}
    if merged_metadata.keys() != topic_metadata.keys():
        raise RuntimeError("Merged bag topic list differs from source bags")
    for topic, metadata in topic_metadata.items():
        for field in ("type", "serialization_format", "offered_qos_profiles"):
            if getattr(metadata, field) != getattr(merged_metadata[topic], field):
                raise RuntimeError(f"Merged bag metadata mismatch for {topic}: {field}")
    verified_counts = dict.fromkeys(topic_metadata, 0)
    verified_digests = dict.fromkeys(topic_metadata, 0)
    previous_timestamp = None
    while merged_reader.has_next():
        topic, data, timestamp = merged_reader.read_next()
        if previous_timestamp is not None and timestamp < previous_timestamp:
            raise RuntimeError("Merged bag playback timestamps are not ordered")
        previous_timestamp = timestamp
        verified_counts[topic] += 1
        update_digest(verified_digests, topic, timestamp, data)
        processed += 1
        if time.monotonic() >= next_report:
            progress(f"Verifying rosbag: {processed}/{total} messages")
            next_report = time.monotonic() + 5
    if verified_counts != expected_counts:
        raise RuntimeError(f"Merged bag count mismatch: expected {expected_counts}, read {verified_counts}")
    for topic, digest in written_digests.items():
        if digest != verified_digests[topic]:
            raise RuntimeError(f"Merged bag timestamp/payload mismatch for {topic}")

    # Flush the verified files before making the final bag available and allowing source cleanup.
    progress("Merged rosbag verified; syncing files to disk...")
    for root, _, filenames in os.walk(temporary_dir):
        for filename in filenames:
            with open(os.path.join(root, filename), "rb") as file:
                os.fsync(file.fileno())
    os.rename(temporary_dir, output_dir)
    directory_fd = os.open(bag_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def start_rosbag_recording(
    bag_dir: str,
    topics: dict[str, "rclpy.qos.QoSProfile | None"],
    topic_regex: str | None = None,
    qos_override_file: str | None = None,
    recording_groups: dict[str, tuple[str, str | None]] | None = None,
    max_cache_size: int | None = None,
    env: dict[str, str] | None = None,
    cpus: str | None = None,
    nice: int | None = None,
) -> subprocess.Popen | RosbagRecorderGroup:
    """Launch ``ros2 bag record`` in the background and return the process handle.

    Args:
        bag_dir: Directory to store the rosbag output.
        topics: Mapping of topic name to ``QoSProfile`` (or *None* for
            default QoS).
        topic_regex: Optional regular expression passed to ``ros2 bag record``
            with ``--regex``. Matching topics, including hidden topics, are
            recorded in addition to the explicitly listed topics.
        qos_override_file: Optional YAML file with additional per-topic QoS
            overrides. Explicit QoS entries in ``topics`` take precedence.
        recording_groups: Optional mapping of bag suffix to ``(include_regex,
            exclude_regex)``. Each group is recorded into its own MCAP bag,
            allowing high-bandwidth streams to be handled independently.
            Cannot be combined with ``topic_regex``.
        max_cache_size: Optional rosbag2 cache size in bytes for each recorder.
        env: Optional environment for the recorder process. When omitted, the
            parent environment is inherited.
        cpus: Optional CPU list for ``taskset -c`` (e.g. ``"7"`` or ``"4-7"``)
            applied via command prefix so the recorder does not inherit the
            control loop's affinity.
        nice: Optional niceness adjustment for ``nice -n`` (e.g. ``10``)
            applied via command prefix.

    On shutdown, send ``SIGINT`` and call ``.wait()`` on a single recorder
    process; call ``.terminate()`` and ``.wait()`` on a ``RosbagRecorderGroup``.
    """
    if topic_regex is not None and recording_groups:
        raise ValueError("topic_regex cannot be combined with recording_groups.")
    qos_overrides = {t: _qos_profile_to_dict(qos) for t, qos in topics.items() if qos is not None}
    if qos_override_file is not None:
        with open(qos_override_file, encoding="utf-8") as f:
            configured_overrides = yaml.safe_load(f) or {}
        if not isinstance(configured_overrides, dict):
            raise ValueError(f"QoS override file must contain a mapping: {qos_override_file}")
        qos_overrides = {**configured_overrides, **qos_overrides}
    if qos_overrides:
        qos_path = os.path.join(bag_dir, "rosbag_qos_overrides.yaml")
        with open(qos_path, "w", encoding="utf-8") as f:
            yaml.dump(qos_overrides, f, default_flow_style=False, sort_keys=False)

    def build_command(output_name: str, include: str | None, exclude: str | None, group_topics) -> list[str]:
        command: list[str] = []
        if nice is not None:
            command += ["nice", "-n", str(nice)]
        if cpus is not None:
            command += ["taskset", "-c", str(cpus)]
        command += ["ros2", "bag", "record", "-o", os.path.join(bag_dir, output_name), "-s", "mcap"]
        if max_cache_size is not None:
            command += ["--max-cache-size", str(max_cache_size)]
        if qos_overrides:
            command += ["--qos-profile-overrides-path", qos_path]
        if include:
            if group_topics:
                explicit_topics = "|".join(re.escape(topic) for topic in group_topics)
                include = f"(?:{include})|^(?:{explicit_topics})$"
            command += ["--regex", include, "--include-hidden-topics"]
            if exclude:
                command += ["--exclude", exclude]
        else:
            command += list(group_topics)
        return command

    commands = [("rosbag", topic_regex, None, topics)]
    if recording_groups:
        # Keep the core stream separate during capture; all streams are merged into the final
        # ``rosbag`` after the recorders have flushed.
        commands = [("rosbag_core", None, None, topics)]
        commands.extend(
            (f"rosbag_{suffix}", include, exclude, {}) for suffix, (include, exclude) in recording_groups.items()
        )
    if not recording_groups:
        return subprocess.Popen(build_command(*commands[0]), env=env)

    processes, output_dirs, log_paths = [], [], []
    group = RosbagRecorderGroup(processes, output_dirs, log_paths)
    try:
        for name, include, exclude, group_topics in commands:
            output_dir = os.path.join(bag_dir, name)
            if os.path.exists(output_dir):
                raise FileExistsError(f"Refusing to overwrite existing bag: {output_dir}")
            log_path = os.path.join(bag_dir, f"{name}.log")
            # No shared terminal/keyboard reader and no stdout pipe that could fill.
            # Fresh logs also prevent a stale 'Recording stopped' from authorizing cleanup.
            with open(log_path, "xb") as log:
                process = subprocess.Popen(
                    build_command(name, include, exclude, group_topics),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env=env,
                )
            processes.append(process)
            output_dirs.append(output_dir)
            log_paths.append(log_path)
    except Exception:
        group.terminate()
        group.wait()
        raise
    return group
