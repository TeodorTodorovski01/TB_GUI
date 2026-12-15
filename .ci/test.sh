#!/bin/bash
# All tests in the robot-like container, from the repo (or worktree) this script is in. Args: test files (default all).
# Files are copied in (tar), not mounted: a :Z mount relabels the tree and breaks test runs in other worktrees.
cd "$(dirname "$0")/.." || exit 1
T=${*:-test_explore.py test_vision.py test_nn.py test_nn_camera.py test_search_sim.py test_ros_thread.py test_runs.py test_runs_more.py test_known_bugs.py test_tester2.py test_known_bugs2.py test_tester3.py test_bugs.py test_nav_maps.py test_stress.py}
tar -c --exclude=.git --exclude=.claude --exclude=__pycache__ . | podman run -i --rm -e STRESS_DRIFT -e STRESS_LEGS -e FAST tbgui-test bash -c \
  "mkdir /w && cd /w && tar -x && source /opt/ros/jazzy/setup.bash && for t in $T; do echo \"== \$t\"; timeout 600 python3 \$t || exit 1; done"
