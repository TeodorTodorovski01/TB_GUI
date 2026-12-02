#!/bin/bash
# All tests in the robot-like container, from the repo (or worktree) this script is in. Args: test files (default all).
cd "$(dirname "$0")/.." || exit 1
T=${*:-test_explore.py test_vision.py test_nn.py test_search_sim.py}
podman run --rm -v "$PWD":/w:z -w /w tbgui-test bash -c "source /opt/ros/jazzy/setup.bash && for t in $T; do echo \"== \$t\"; timeout 600 python3 \$t || exit 1; done"
