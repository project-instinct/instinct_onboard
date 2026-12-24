"""Robot-agnostic host/process health monitor for a long-running deployment.

Can be spawned (e.g., nice'd) by an entry script while rosbag recording is active. It
subscribes to nothing -- robot data is already in the bag -- and publishes only
``/system_monitor/diagnostics`` (``diagnostic_msgs/DiagnosticArray``) every ``--interval`` s with:

* ``host_resources``: CPU %, load average, RAM used/available/total, max thermal zone, disk free.
* ``process_stats`` (when ``--pid`` is given): alive, CPU %, RSS, threads, context switches.

Dependencies: ``rclpy``, ``diagnostic_msgs`` and the Python stdlib only.
"""

import argparse
import os
import signal
import socket
import sys
import time

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

DIAG_TOPIC = "/system_monitor/diagnostics"
OK, WARN, ERROR = DiagnosticStatus.OK, DiagnosticStatus.WARN, DiagnosticStatus.ERROR


def _stderr(line):
    print(line, file=sys.stderr, flush=True)


def _read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _num(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _fmt(value, spec="{:.1f}"):
    """Format a possibly-NaN number as ``n/a`` instead of ``nan``."""
    return "n/a" if value is None or value != value else spec.format(value)


class GenericSystemMonitor(Node):
    def __init__(self, args):
        super().__init__("system_monitor")
        self.args, self.pid = args, args.pid
        self._cpu_prev = self._pid_cpu_prev = None
        self._prev_levels = {}
        diag_qos = QoSProfile(
            depth=10,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.diag_pub = self.create_publisher(DiagnosticArray, DIAG_TOPIC, diag_qos)
        self.create_timer(float(args.interval), self._tick)
        _stderr(f"[system_monitor] started (pid {os.getpid()}, watching pid {self.pid})")

    # ---------------------------------------------------------------- metrics
    def _host_metrics(self):
        m = {
            "max_temp_c": float("nan"),
            "disk_free_gb": float("nan"),
            "disk_free_pct": float("nan"),
            "disk_path": self.args.bagdir or os.path.expanduser("~"),
        }
        lines = _read("/proc/stat").splitlines()
        fields = [int(x) for x in lines[0].split()[1:]] if lines else []
        if len(fields) >= 4:
            idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
            total = sum(fields)
            if self._cpu_prev and total > self._cpu_prev[0]:  # CPU % since the last tick
                m["cpu_pct"] = 100.0 * (1.0 - (idle - self._cpu_prev[1]) / (total - self._cpu_prev[0]))
            self._cpu_prev = (total, idle)
        try:
            m["load_1m"], m["load_5m"], m["load_15m"] = os.getloadavg()
        except OSError:
            pass
        mem = {}
        for row in _read("/proc/meminfo").splitlines():
            key, _, rest = row.partition(":")
            mem[key] = _num((rest.split() or ["0"])[0]) / 1024.0
        m["ram_total_mb"], m["ram_avail_mb"] = mem.get("MemTotal", 0.0), mem.get("MemAvailable", 0.0)
        m["ram_used_mb"] = max(0.0, m["ram_total_mb"] - m["ram_avail_mb"])
        if os.path.isdir("/sys/class/thermal"):
            for zone in sorted(z for z in os.listdir("/sys/class/thermal") if z.startswith("thermal_zone")):
                v = _num(_read(f"/sys/class/thermal/{zone}/temp").strip(), float("nan"))
                v = v / 1000.0 if v > 200.0 else v
                if v == v and (m["max_temp_c"] != m["max_temp_c"] or v > m["max_temp_c"]):
                    m["max_temp_c"] = v
        try:
            sv = os.statvfs(m["disk_path"])
            m["disk_free_gb"] = sv.f_bavail * sv.f_frsize / 1e9
            if sv.f_blocks:
                m["disk_free_pct"] = 100.0 * sv.f_bavail / sv.f_blocks
        except OSError:
            pass
        return m

    def _process_metrics(self, pid):
        out, stat = {"alive": False}, _read(f"/proc/{pid}/stat") if pid else ""
        if not stat:
            return out
        out["alive"] = True
        parts = stat.rsplit(")", 1)[-1].split()
        try:
            ticks, now = _num(parts[11]) + _num(parts[12]), time.monotonic()  # utime + stime
            if self._pid_cpu_prev and now > self._pid_cpu_prev[1]:
                out["cpu_pct"] = (
                    100.0 * (ticks - self._pid_cpu_prev[0]) / os.sysconf("SC_CLK_TCK") / (now - self._pid_cpu_prev[1])
                )
            self._pid_cpu_prev = (ticks, now)
            out["rss_mb"] = _num(parts[21]) * os.sysconf("SC_PAGE_SIZE") / 1e6
            out["threads"] = int(_num(parts[17]))
        except (IndexError, ValueError):
            pass
        for row in _read(f"/proc/{pid}/status").splitlines():
            if row.startswith("voluntary_ctxt_switches:"):
                out["voluntary_ctxt_switches"] = row.split(":", 1)[1].strip()
            elif row.startswith("nonvoluntary_ctxt_switches:"):
                out["involuntary_ctxt_switches"] = row.split(":", 1)[1].strip()
        return out

    def _status(self, name, level, message, values):
        st = DiagnosticStatus(name=name, hardware_id=socket.gethostname(), level=level, message=message)
        st.values = [KeyValue(key=str(k), value=str(v)) for k, v in values.items()]
        prev = self._prev_levels.get(name, OK)
        if level in (WARN, ERROR) and level > prev:  # one stderr line per transition into trouble
            _stderr(f"[system_monitor] {name}: {message}")
        self._prev_levels[name] = level
        return st

    # ---------------------------------------------------------------- statuses
    def _host_status(self):
        m = self._host_metrics()
        cpu_str = f"{m['cpu_pct']:.0f}%" if "cpu_pct" in m else "n/a"
        level, msg = OK, f"cpu {cpu_str}, ram {m['ram_used_mb']:.0f}/{m['ram_total_mb']:.0f} MiB"
        if m["ram_total_mb"] and m["ram_avail_mb"] / m["ram_total_mb"] < 0.05:
            level, msg = WARN, f"low RAM: {m['ram_avail_mb']:.0f} MiB free"
        elif m["disk_free_pct"] == m["disk_free_pct"] and m["disk_free_pct"] < 5.0:
            level, msg = WARN, f"low disk on {m['disk_path']}: {m['disk_free_gb']:.1f} GB free"
        elif m["max_temp_c"] == m["max_temp_c"] and m["max_temp_c"] > 95.0:
            level, msg = WARN, f"thermal {m['max_temp_c']:.0f} C"
        return self._status(
            "host_resources",
            level,
            msg,
            {
                "cpu_pct": _fmt(m.get("cpu_pct")),
                "load_1m": _fmt(m.get("load_1m"), "{:.2f}"),
                "load_5m": _fmt(m.get("load_5m"), "{:.2f}"),
                "load_15m": _fmt(m.get("load_15m"), "{:.2f}"),
                "ram_used_mb": f"{m['ram_used_mb']:.0f}",
                "ram_avail_mb": f"{m['ram_avail_mb']:.0f}",
                "ram_total_mb": f"{m['ram_total_mb']:.0f}",
                "max_temp_c": _fmt(m["max_temp_c"]),
                "disk_free_gb": _fmt(m["disk_free_gb"], "{:.2f}"),
                "disk_path": m["disk_path"],
            },
        )

    def _process_status(self, pid):
        p = self._process_metrics(pid) if pid else None
        if p is None:
            return None
        if not p["alive"]:
            return self._status("process_stats", ERROR, f"process {pid} is not running", {"pid": pid, "alive": 0})
        msg = f"pid {pid} alive, cpu {p.get('cpu_pct', 0.0):.0f}%, rss {p.get('rss_mb', 0.0):.0f} MiB"
        return self._status(
            "process_stats",
            OK,
            msg,
            {
                "pid": pid,
                "alive": 1,
                "cpu_pct": _fmt(p.get("cpu_pct")),
                "rss_mb": _fmt(p.get("rss_mb"), "{:.0f}"),
                "threads": p.get("threads", "n/a"),
                "voluntary_ctxt_switches": p.get("voluntary_ctxt_switches", "n/a"),
                "involuntary_ctxt_switches": p.get("involuntary_ctxt_switches", "n/a"),
            },
        )

    def _tick(self):
        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        arr.status = [self._host_status()]
        proc = self._process_status(self.pid)
        if proc is not None:
            arr.status.append(proc)
        self.diag_pub.publish(arr)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generic host/process health monitor")
    parser.add_argument("--pid", type=int, default=None, help="process to watch")
    parser.add_argument("--bagdir", type=str, default=None, help="path for the disk-free check")
    parser.add_argument("--interval", type=float, default=1.0, help="diagnostics period (s)")
    args = parser.parse_args(argv)
    if args.interval <= 0:
        parser.error("--interval must be > 0")

    rclpy.init(args=None)
    node = GenericSystemMonitor(args)

    def _shutdown(_signum, _frame):
        _stderr("[system_monitor] signal received, shutting down")
        if rclpy.ok():
            rclpy.shutdown()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):  # noqa: BLE001 - shutdown must not raise
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
