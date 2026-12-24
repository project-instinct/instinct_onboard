import os
import signal
import subprocess
import sys
import time

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import TransformStamped
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from tf2_ros import TransformBroadcaster

from instinct_onboard.agents.base import AgentStatus, ColdStartAgent
from instinct_onboard.agents.tracking_agent import TrackerAgent
from instinct_onboard.joystick import UnitreeJoyStick
from instinct_onboard.ros_nodes.unitree import UnitreeNode
from instinct_onboard.system_monitor import DIAG_TOPIC
from instinct_onboard.utils import (
    log_deployment_info,
    log_git_repo_status,
    make_deployment_log_dir,
    start_rosbag_recording,
)

"""
G1 Tracking Node

A ROS2 node for controlling Unitree G1 robot using basic tracking agent without depth perception.
This script executes pre-recorded motion sequences by tracking joint positions and velocities
from motion files.

Features:
    - TrackerAgent for motion sequence playback
    - Cold start agent for safe initialization
    - Motion visualization via joint states and TF
    - Simple two-agent workflow

Command-Line Arguments:
    Required:
        --logdir PATH          Directory containing the trained tracking agent model
                              (must contain exported/actor.onnx)
        --motion_dir PATH      Directory containing retargeted motion files (.npz format)

    Optional:
        --startup_step_size FLOAT
                              Startup step size for cold start agent (default: 0.2)
        --nodryrun            Disable dry run mode (default: False, runs in dry run mode)
        --kpkd_factor FLOAT   KP/KD gain multiplier for cold start agent (default: 1.0)
        --record              Log deployment metadata/git status, launch system_monitor,
                              and record an MCAP rosbag under deployment_logs/ (default: False)
        --monitor_interval FLOAT
                              Diagnostics publish period in seconds when --record is set (default: 1.0)
        --debug                Enable debug mode with debugpy (listens on 0.0.0.0:6789)

Agent Workflow:
    1. Cold Start Agent (initial state)
       - Automatically starts when node launches
       - Transitions robot to initial pose from motion file
       - Press 'L1' button to switch to tracking agent after completion

    2. Tracking Agent
       - Executes motion sequences from motion files
       - Press 'A' button to match motion to current robot heading
       - Automatically turns off motors and exits when motion completes

Joystick Controls:
    A Button:     Match tracking motion to current robot heading
    L1 Button:   Switch from cold start to tracking agent

Example Usage:
    Basic usage with required arguments:
        python g1_track.py --logdir /path/to/tracking/model --motion_dir /path/to/motions

    Real robot control (disable dry run):
        python g1_track.py \\
            --logdir /path/to/tracking/model \\
            --motion_dir /path/to/motions \\
            --nodryrun

    With custom startup parameters:
        python g1_track.py \\
            --logdir /path/to/tracking/model \\
            --motion_dir /path/to/motions \\
            --startup_step_size 0.3 \\
            --kpkd_factor 1.5

    Debug mode:
        python g1_track.py \\
            --logdir /path/to/tracking/model \\
            --motion_dir /path/to/motions \\
            --debug

Notes:
    - The script runs at 50Hz main loop frequency (20ms period)
    - Robot configuration: G1_29Dof_TorsoBase (29 degrees of freedom)
    - This script does NOT use depth camera (unlike g1_perceptive_track.py)
    - Motion visualization publishes joint states and TF transforms for RViz
"""


class G1TrackingNode(UnitreeNode):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.available_agents = dict()
        self.current_agent_name: str | None = None

    def register_agent(self, name: str, agent):
        self.available_agents[name] = agent

    def check_buffers_ready(self):
        """Also wait for the first wireless-controller message before the main loop."""
        if not super().check_buffers_ready():
            return False
        return self._joystick.data.ly is not None

    def start_ros_handlers(self):
        super().start_ros_handlers()
        # build the joint state publisher and base_link tf publisher
        self.joint_state_publisher = self.create_publisher(JointState, "joint_states", 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        # start the main loop with 20ms duration
        main_loop_duration = 0.02
        self.get_logger().info(f"Starting main loop with duration: {main_loop_duration} seconds.")
        self.main_loop_timer = self.create_timer(main_loop_duration, self.main_loop_callback)
        # start the visualization timer with 100ms duration
        vis_duration = 0.1
        self.vis_timer = self.create_timer(vis_duration, self.vis_callback)

    def main_loop_callback(self):
        if self.current_agent_name is None:
            self.get_logger().info("Starting cold start agent automatically.")
            self.get_logger().info("Press 'A' button to match motion to current heading.", throttle_duration_sec=2.0)
            self.current_agent_name = "cold_start"
            self.available_agents[self.current_agent_name].reset()
            return

        if self._joystick.data.A:
            self.get_logger().info("A button pressed, matching motion to current heading.", throttle_duration_sec=2.0)
            self.available_agents["tracking"].match_to_current_heading()

        elif self.current_agent_name == "cold_start":
            tjs, status = self.available_agents[self.current_agent_name].step()
            if status != AgentStatus.Working:
                self.get_logger().info(
                    "ColdStartAgent done, press 'L1' to switch to tracking agent.", throttle_duration_sec=10.0
                )
            self.send_target_joint_state(tjs)
            if status != AgentStatus.Working and (self._joystick.data.L1):
                self.get_logger().info("L1 button pressed, switching to tracking agent.")
                self.current_agent_name = "tracking"
                self.available_agents[self.current_agent_name].reset()

        elif self.current_agent_name == "tracking":
            tjs, status = self.available_agents[self.current_agent_name].step()
            self.send_target_joint_state(tjs)
            if status == AgentStatus.Ended:
                self.get_logger().info("TrackingAgent done, turning off motors.")
                self._turn_off_motors()
                sys.exit(0)

    def vis_callback(self):
        agent: TrackerAgent = self.available_agents["tracking"]
        cursor = agent.motion_cursor_idx
        # Publish JointState for target joints
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = self.sim_joint_names
        joint_pos = agent.motion_data.joint_pos[cursor]
        joint_vel = agent.motion_data.joint_vel[cursor]
        js.position = joint_pos.tolist()
        js.velocity = joint_vel.tolist()
        js.effort = [0.0] * len(joint_pos)
        self.joint_state_publisher.publish(js)
        # Broadcast TF for target base
        pos = agent.motion_data.base_pos[cursor]
        quat = agent.motion_data.base_quat[cursor]
        t = TransformStamped()
        t.header.stamp = js.header.stamp
        t.header.frame_id = "world"
        t.child_frame_id = "torso_link"
        t.transform.translation.x = float(pos[0])
        t.transform.translation.y = float(pos[1])
        t.transform.translation.z = float(pos[2])
        t.transform.rotation.w = float(quat[0])
        t.transform.rotation.x = float(quat[1])
        t.transform.rotation.y = float(quat[2])
        t.transform.rotation.z = float(quat[3])
        self.tf_broadcaster.sendTransform(t)


def main(args):
    rclpy.init()

    node = G1TrackingNode(
        robot_class_name="G1_29Dof_TorsoBase",
        dryrun=not args.nodryrun,
    )

    # Wire up the wireless controller (joystick) for agent switching.
    joystick_topic = "/wirelesscontroller"
    joystick = UnitreeJoyStick(node, joy_stick_topic=joystick_topic)
    node._joystick = joystick

    tracking_agent = TrackerAgent(
        logdir=args.logdir,
        motion_file_dir=args.motion_dir,
        ros_node=node,
    )
    cold_start_agent = tracking_agent.get_cold_start_agent(args.startup_step_size, args.kpkd_factor)

    node.register_agent("cold_start", cold_start_agent)
    node.register_agent("tracking", tracking_agent)

    node.start_ros_handlers()
    monitor_proc = None
    rosbag_proc = None
    try:
        if args.record:
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            run_name = f"g1_track_{'dryrun' if node.dryrun else 'nodryrun'}"
            log_dir = make_deployment_log_dir(run_name)
            log_git_repo_status(log_dir, repo_root)
            monitor_proc = subprocess.Popen(
                [
                    "nice",
                    "-n",
                    "10",
                    sys.executable,
                    "-m",
                    "instinct_onboard.system_monitor",
                    "--pid",
                    str(os.getpid()),
                    "--bagdir",
                    log_dir,
                    "--interval",
                    str(args.monitor_interval),
                ]
            )
            tf_static_qos = QoSProfile(
                depth=100,
                history=HistoryPolicy.KEEP_LAST,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            record_topics = {
                "/rosout": None,
                "/tf": None,
                "/tf_static": tf_static_qos,
                "/parameter_events": None,
                node.low_state_topic: None,
                node.low_cmd_topic: None,
                joystick_topic: None,
                "/lf/bmsstate": None,
                "/joint_states": None,
                "/raw_actions": None,
                DIAG_TOPIC: None,
            }
            if node.imu_state_topic is not None:
                record_topics[node.imu_state_topic] = None
            rosbag_proc = start_rosbag_recording(log_dir, record_topics)
            bag_path = os.path.join(log_dir, "rosbag")
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if rosbag_proc.poll() is not None or os.path.isdir(bag_path):
                    break
                time.sleep(0.1)
            log_deployment_info(
                log_dir,
                script="g1_track.py",
                argv=sys.argv,
                logdir=args.logdir,
                motion_dir=args.motion_dir,
                dryrun=node.dryrun,
                robot_class_name=node.robot_class_name,
                low_cmd_topic=node.low_cmd_topic,
                startup_step_size=args.startup_step_size,
                kpkd_factor=args.kpkd_factor,
            )
            if rosbag_proc.poll() is not None:
                raise RuntimeError(f"ros2 bag record exited immediately with code {rosbag_proc.returncode}.")
            if not os.path.isdir(bag_path):
                node.get_logger().warn(f"rosbag directory '{bag_path}' not created within 5s; recorder still running.")

            def _check_rosbag_alive():
                if rosbag_proc.poll() is not None:
                    node.get_logger().error(
                        f"ros2 bag record exited unexpectedly with code {rosbag_proc.returncode}.",
                        throttle_duration_sec=5.0,
                    )

            node.rosbag_watch_timer = node.create_timer(1.0, _check_rosbag_alive)
            node.get_logger().info(f"Recording deployment logs and rosbag to '{log_dir}'.")

        node.get_logger().info("G1TrackingNode is ready to run.")
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("Keyboard interrupt received, shutting down...")
    finally:
        if rosbag_proc is not None:
            if rosbag_proc.poll() is None:
                rosbag_proc.send_signal(signal.SIGINT)
                try:
                    rosbag_proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    print(
                        f"Rosbag recorder PID {rosbag_proc.pid} did not exit in 30s; leaving it running to avoid "
                        f"corrupting the bag. Stop it manually with: kill -INT {rosbag_proc.pid}"
                    )
            if rosbag_proc.returncode is not None and rosbag_proc.returncode not in (0, -signal.SIGINT):
                print(f"ERROR: ros2 bag record exited with unexpected code {rosbag_proc.returncode}.")
        if monitor_proc is not None and monitor_proc.poll() is None:
            monitor_proc.terminate()
            try:
                monitor_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                monitor_proc.kill()
                monitor_proc.wait()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print("Node shutdown complete.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="G1 Tracking Node")
    parser.add_argument(
        "--logdir",
        type=str,
        help="Directory to load the agent from",
    )
    parser.add_argument(
        "--motion_dir",
        type=str,
        help="Path to the motion file",
    )
    parser.add_argument(
        "--startup_step_size",
        type=float,
        default=0.2,
        help="Startup step size for the cold start agent (default: 0.2)",
    )
    parser.add_argument(
        "--nodryrun",
        action="store_true",
        default=False,
        help="Run the node without dry run mode (default: False)",
    )
    parser.add_argument(
        "--kpkd_factor",
        type=float,
        default=1.0,
        help="KPKD factor for the cold start agent (default: 1.0)",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        default=False,
        help="Log deployment info/git status, run system_monitor, and record rosbag (default: False)",
    )
    parser.add_argument(
        "--monitor_interval",
        type=float,
        default=1.0,
        help="Diagnostics publish period in seconds when --record is set (default: 1.0)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Enable debug mode (default: False)",
    )

    args = parser.parse_args()

    if args.debug:
        import debugpy

        ip_address = ("0.0.0.0", 6789)
        print("Process: " + " ".join(sys.argv[:]))
        print("Is waiting for attach at address: %s:%d" % ip_address, flush=True)
        debugpy.listen(ip_address)
        debugpy.wait_for_client()
        debugpy.breakpoint()

    main(args)
