#!/usr/bin/env bash

#==
# Configurations
#==

# Exits if error occurs
set -e

# Set tab-spaces
tabs 4

# get source directory
export INSTINCT_ONBOARD_PATH="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# ROS2 distro used for apt packages, the ros2_numpy branch and setup.bash
# (override with: export ROS_DISTRO=jazzy)
ROS_DISTRO=${ROS_DISTRO:-humble}

#==
# Helper functions
#==

# extract the python executable
extract_python_exe() {
    if ! [[ -z "${CONDA_PREFIX}" ]]; then
        local python_exe=${CONDA_PREFIX}/bin/python
    elif ! [[ -z "${VIRTUAL_ENV}" ]]; then
        local python_exe=${VIRTUAL_ENV}/bin/python
    else
        local python_exe=$(which python3 2>/dev/null || which python 2>/dev/null)
    fi
    if [ ! -f "${python_exe}" ]; then
        echo -e "[ERROR] Unable to find any Python executable at path: '${python_exe}'" >&2
        echo -e "\tThis could be due to the following reasons:" >&2
        echo -e "\t1. Conda environment is not activated." >&2
        echo -e "\t2. Python is not installed." >&2
        exit 1
    fi
    echo ${python_exe}
}

# find pip command based on virtualization
extract_pip_command() {
    if [ -n "${VIRTUAL_ENV}" ] && [ -f "${VIRTUAL_ENV}/pyvenv.cfg" ] && grep -q "uv" "${VIRTUAL_ENV}/pyvenv.cfg"; then
        pip_command="uv pip install"
    else
        python_exe=$(extract_python_exe)
        pip_command="${python_exe} -m pip install"
    fi
    echo ${pip_command}
}

# map ROS2 distro to the matching python version
python_version_for_ros_distro() {
    case "$1" in
        jazzy)  echo "3.12" ;;
        *)      echo "3.10" ;;  # humble and older
    esac
}

# install a system package, with or without sudo
apt_install() {
    if [ "$EUID" -ne 0 ]; then
        sudo apt-get update && sudo apt-get install -y --no-install-recommends "$@"
    else
        apt-get update && apt-get install -y --no-install-recommends "$@"
    fi
}

# download and install miniconda non-interactively
install_miniconda() {
    local conda_home=$1
    echo "[INFO] Installing miniconda to '${conda_home}'..."
    local installer=/tmp/miniconda3-installer.sh
    wget -O ${installer} "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-$(uname -m).sh"
    bash ${installer} -b -p ${conda_home}
    rm -f ${installer}
}

# make the conda command available: source the default miniconda profile script,
# or ask the user where conda is installed / offer to install it
source_conda() {
    # conda is already available in this shell
    if command -v conda &> /dev/null; then
        return 0
    fi

    # try the default miniconda location
    local conda_home=/home/$USER/miniconda3
    if [ -f "${conda_home}/etc/profile.d/conda.sh" ]; then
        echo "[INFO] Sourcing conda from ${conda_home}/etc/profile.d/conda.sh"
        source "${conda_home}/etc/profile.d/conda.sh"
        return 0
    fi

    # conda was not found: ask the user where it is, or offer to install it
    echo "[WARNING] Conda could not be found on this machine."
    if ! read -p "[INPUT] Conda installation prefix (leave empty to install miniconda to '${conda_home}'): " -r conda_prefix; then
        echo -e "[ERROR] Cannot prompt for the conda location in a non-interactive shell." >&2
        echo -e "\tInstall conda or make it available in PATH, then try again." >&2
        exit 1
    fi
    if [ -n "${conda_prefix}" ]; then
        if [ ! -f "${conda_prefix}/etc/profile.d/conda.sh" ]; then
            echo "[ERROR] No conda installation found at '${conda_prefix}'." >&2
            exit 1
        fi
        echo "[INFO] Sourcing conda from ${conda_prefix}/etc/profile.d/conda.sh"
        source "${conda_prefix}/etc/profile.d/conda.sh"
    else
        install_miniconda "${conda_home}"
        source "${conda_home}/etc/profile.d/conda.sh"
    fi
}

# setup anaconda environment for instinct_onboard
setup_conda_env() {
    local env_name=$1
    source_conda

    # check if the environment exists
    if { conda env list | grep -w ${env_name}; } >/dev/null 2>&1; then
        echo -e "[INFO] Conda environment named '${env_name}' already exists."
    else
        local python_version=$(python_version_for_ros_distro ${ROS_DISTRO})
        echo -e "[INFO] Creating conda environment '${env_name}' (python=${python_version}, ROS2 ${ROS_DISTRO})..."
        conda create -n ${env_name} python=${python_version} -y
    fi

    # add information to the user about the next steps
    echo -e "[INFO] Conda environment '${env_name}' is ready.\n"
    echo -e "\t\t1. To activate the environment, run:                conda activate ${env_name}"
    echo -e "\t\t2. To install instinct_onboard, run:                instinct_onboard.sh -i"
    echo -e "\t\t3. To build the ROS2 dependencies, run:             instinct_onboard.sh -r"
    echo -e "\n"
}

# require an active python virtual environment (conda preferred) for installation
require_python_env() {
    if [ -n "${CONDA_PREFIX}" ]; then
        echo "[INFO] Using conda environment '${CONDA_DEFAULT_ENV}' (${CONDA_PREFIX})"
    elif [ -n "${VIRTUAL_ENV}" ]; then
        echo "[INFO] Using python virtual environment (${VIRTUAL_ENV})"
    else
        echo -e "[ERROR] No python virtual environment is active." >&2
        echo -e "\tActivate a conda environment first (e.g. 'conda activate <name>')," >&2
        echo -e "\tor create one with: $(basename "$0") -c" >&2
        exit 1
    fi
}

# install the instinct_onboard package into the active python environment
install_onboard() {
    pip_command=$(extract_pip_command)

    # on Jetson (aarch64), PyPI does not publish onnxruntime-gpu — install it from the
    # Jetson AI Lab index first so the setup.py requirement is already satisfied
    if [ "$(uname -m)" = "aarch64" ]; then
        echo "[INFO] aarch64 detected: installing onnxruntime-gpu from the Jetson AI Lab index (JetPack 6 / cu126)..."
        ${pip_command} onnxruntime-gpu --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
    fi

    # ask the user about OpenCV: pip ships CPU-only builds, GPU OpenCV must be compiled
    # from source (-D WITH_CUDA=ON) afterwards
    read -p "[INPUT] Install CPU OpenCV (opencv-python) via pip? Answer 'n' to build GPU OpenCV from source later. [Y/n] " -r
    if [[ ${REPLY} =~ ^[Nn]$ ]]; then
        ${pip_command} --editable "${INSTINCT_ONBOARD_PATH}[noopencv]"
        echo "[INFO] Skipped OpenCV. Build the GPU version from source with -D WITH_CUDA=ON (see README.md)."
    else
        ${pip_command} --editable "${INSTINCT_ONBOARD_PATH}[all]"
        # opencv-python metadata requires numpy>=2 but works at runtime with numpy<2
        ${pip_command} "numpy<2"
    fi
}

# build the ROS2 dependencies (ros2_numpy, motion_target_msgs) with colcon
# the colcon workspace lives next to this repository, at ../colcon_ws
setup_ros_deps() {
    local colcon_ws=$(dirname ${INSTINCT_ONBOARD_PATH})/colcon_ws

    # system dependencies
    if ! command -v colcon &> /dev/null; then
        echo "[INFO] Installing colcon..."
        apt_install python3-colcon-common-extensions
    fi
    echo "[INFO] Installing ROS2 system dependencies for '${ROS_DISTRO}'..."
    apt_install ros-${ROS_DISTRO}-tf-transformations ros-${ROS_DISTRO}-rosbag2-storage-mcap

    # prepare the workspace: symlink motion_target_msgs (kept in this repo), clone ros2_numpy
    mkdir -p ${colcon_ws}/src
    ln -sfn ${INSTINCT_ONBOARD_PATH}/motion_target_msgs ${colcon_ws}/src/motion_target_msgs
    if [ ! -d "${colcon_ws}/src/ros2_numpy" ]; then
        echo "[INFO] Cloning Box-Robotics/ros2_numpy (${ROS_DISTRO} branch)..."
        git clone -b ${ROS_DISTRO} https://github.com/Box-Robotics/ros2_numpy.git ${colcon_ws}/src/ros2_numpy
    else
        echo "[INFO] ros2_numpy already exists at ${colcon_ws}/src/ros2_numpy."
    fi

    # build and remind the user to source the overlay
    source /opt/ros/${ROS_DISTRO}/setup.bash
    cd ${colcon_ws}
    colcon build --packages-select ros2_numpy motion_target_msgs
    cd - > /dev/null
    echo -e "[INFO] ROS2 dependencies built in '${colcon_ws}'.\n"
    echo -e "\t\tAdd this line to your activation script, after the ROS2 system setup:"
    echo -e "\t\t\tsource ${colcon_ws}/install/setup.bash\n"
}

# print the usage description
print_help () {
    echo -e "\nusage: $(basename "$0") [-h] [-i] [-r] [-f] [-p] [-c [NAME]] -- Utility to manage the instinct_onboard package."
    echo -e "\noptional arguments:"
    echo -e "\t-h, --help           Display the help content."
    echo -e "\t-i, --install        Install instinct_onboard into the active python environment."
    echo -e "\t-r, --ros            Build the ROS2 dependencies (ros2_numpy, motion_target_msgs) with colcon."
    echo -e "\t                     The colcon workspace is created at '../colcon_ws' next to this repository."
    echo -e "\t-f, --format         Run pre-commit to format the code and check lints."
    echo -e "\t-p, --python         Run the python executable provided by the active environment."
    echo -e "\t-c, --conda [NAME]   Create the conda environment. Asks for the name if not provided."
    echo -e "\nenvironment variables:"
    echo -e "\tROS_DISTRO           ROS2 distro to set up against (default: 'humble')."
    echo -e "\n" >&2
}


#==
# Main
#==

# check argument provided
if [ -z "$*" ]; then
    echo "[Error] No arguments provided." >&2;
    print_help
    exit 0
fi

# pass the arguments
while [[ $# -gt 0 ]]; do
    # read the key
    case "$1" in
        -i|--install)
            # install the package in the active python environment
            echo "[INFO] Installing instinct_onboard from ${INSTINCT_ONBOARD_PATH}..."
            require_python_env
            install_onboard
            shift # past argument
            ;;
        -r|--ros)
            # build the ROS2 dependencies with colcon
            setup_ros_deps
            shift # past argument
            ;;
        -c|--conda)
            # ask for the environment name if not provided
            if [ -z "$2" ]; then
                read -p "[INPUT] Conda environment name [instinct_onboard]: " -r conda_env_name
                conda_env_name=${conda_env_name:-instinct_onboard}
            else
                conda_env_name=$2
                shift # past argument
            fi
            echo "[INFO] Using conda environment name: ${conda_env_name}"
            # setup the conda environment for instinct_onboard
            setup_conda_env ${conda_env_name}
            shift # past argument
            ;;
        -f|--format)
            # reset the python path to avoid conflicts with pre-commit
            if [ -n "${CONDA_DEFAULT_ENV}" ] || [ -n "${VIRTUAL_ENV}" ]; then
                cache_pythonpath=${PYTHONPATH}
                export PYTHONPATH=""
            fi
            # run the formatter over the repository
            if ! command -v pre-commit &>/dev/null; then
                echo "[INFO] Installing pre-commit..."
                pip_command=$(extract_pip_command)
                ${pip_command} pre-commit
            fi
            echo "[INFO] Formatting the repository..."
            cd ${INSTINCT_ONBOARD_PATH}
            pre-commit run --all-files
            cd - > /dev/null
            if [ -n "${CONDA_DEFAULT_ENV}" ] || [ -n "${VIRTUAL_ENV}" ]; then
                export PYTHONPATH=${cache_pythonpath}
            fi
            shift # past argument
            break
            ;;
        -p|--python)
            python_exe=$(extract_python_exe)
            echo "[INFO] Using python from: ${python_exe}"
            shift # past argument
            ${python_exe} "$@"
            break
            ;;
        -h|--help)
            print_help
            exit 0
            ;;
        *) # unknown option
            echo "[Error] Invalid argument provided: $1"
            print_help
            exit 1
            ;;
    esac
done
