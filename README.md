# Instinct Onboard

This is the onboard code for Project Instinct. Dsgiend for supporting the inference of the network on different robot manufacturing platforms.

***NOTE*** Current projects are only tested on Ubuntu 22.04 and ROS2 Humble with Unitree G1's Jetson Orin NX, 29Dof version.

## Prerequisites
- Ubuntu
- ROS2
- Python

### Installation (Unitree G1 Jetson Orin NX)

- JetPack
    ```bash
    sudo apt-get update
    sudo apt install nvidia-jetpack
    ```

- Install crc module

    Follow the instruction of [crc_module](https://github.com/ZiwenZhuang/g1_crc) and copy the product (`crc_module.so`) to where you launch the python script.

- Install `unitree_hg` and `unitree_go` message definitions


### Installation (Common)

- Make sure mcap storage for ros2 installed
    ```bash
    sudo apt install ros-{ROS_VERSION}-rosbag2-storage-mcap
    ```

- python virtual environment
    ```bash
    sudo apt-get install python3-venv
    python3 -m venv instinct_venv
    source instinct_venv/bin/activate
    ```

- Install onboard python packages with automatic GPU detection (But with no OpenCV libraries)
    ```bash
    pip install -e .
    ```
    This will automatically detect if GPU/CUDA is available and install the appropriate ONNX Runtime version.

    - Installation options:
        ```bash
        # Default installation (includes all dependencies including OpenCV libraries)
        pip install -e .[all]

        # No OpenCV dependencies installation
        pip install -e .[noopencv]
        ```

- Make sure `cv2` is accessible in the python environment. You can test it by running `import cv2` in the python shell.

    - `pip install opencv-python` or follow the instruction on [Geek for Geeks](https://www.geeksforgeeks.org/python/getting-started-with-opencv-cuda-module/) to build your own OpenCV with CUDA support.

- Notes:
    - ONNX Runtime version is auto-detected (GPU if available, CPU otherwise)
    - Use environment variables to override detection: `FORCE_CPU=1 pip install -e .` or `FORCE_GPU=1 pip install -e .`
    - If you want to build your GPU version OpenCV from source, you can install `instinct_onboard` with `[noopencv]` option.


## Code Structure Introduction

### ROS nodes

- In `instinct_onboard/ros_nodes/`, you can find the ROS nodes that are used to communicate with the robot.

- To avoid diamond inheritance, each function-specific ROS node should be implemented in a dedicated file with Mixin class.

- Please inherit everything you need in the script as well as the state machine logic in your main-entry script. (in `scripts/`)

### Agents

- In `instinct_onboard/agents/`, you can find the agents that are used to run the network (as well as collect the observations).

- Do NOT scale the action of the network output. The action scaling happens in the ros node side.

## Maintenance & Logging Utilities

- `instinct_onboard.sh`: Helper script to manage the environment and repository:
    - `./instinct_onboard.sh -c [NAME]`: Create a conda environment matching `ROS_DISTRO` (default `humble`).
    - `./instinct_onboard.sh -i`: Install `instinct_onboard` in editable mode (handles Jetson `aarch64` `onnxruntime-gpu` and optional CPU OpenCV).
    - `./instinct_onboard.sh -r`: Build `ros2_numpy` and `motion_target_msgs` in `../colcon_ws`.
    - `./instinct_onboard.sh -f`: Run `pre-commit run --all-files`.
    - `./instinct_onboard.sh -p [ARGS...]`: Run Python from the active environment.

- `instinct_onboard/system_monitor.py`: Standalone, robot-agnostic ROS2 health monitor that publishes `/system_monitor/diagnostics` (`diagnostic_msgs/DiagnosticArray`) with host CPU/RAM/thermal/disk metrics and optional per-process stats:
    ```bash
    python -m instinct_onboard.system_monitor --pid <PID> --bagdir <LOG_DIR> --interval 1.0
    ```

- Deployment logging and rosbag helpers in `instinct_onboard/utils.py`:
    - `make_deployment_log_dir(run_name)`: Creates a unique `deployment_logs/<YYYYMMDDHHMM>_<run_name>/` (appending `_<n>` on collision).
    - `log_git_repo_status(log_dir, repo_dir)`: Saves commit, branch, status, and diff.
    - `get_mac_address()` / `collect_compute_load_info(companion_keywords=("rosbag",))` / `log_deployment_info(log_dir, **info)`: Records deployment metadata (`robot_host_name`, `robot_mac_address`, and CPU load/affinity/scheduler info by default) into `deployment_info.yaml`.
    - `start_rosbag_recording(...)`, `RosbagRecorderGroup`, `merge_rosbag_recordings(...)`: Manages single or grouped MCAP rosbag recording, safe shutdown verification, and verified merging.
