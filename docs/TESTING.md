# Testing

## Automated (PC)

Robot-like container (ROS Jazzy, OpenCV 4.6): `podman build -t tbgui-test .ci` once, then `.ci/test.sh`
(all files below), or `.ci/test.sh test_x.py ...` for some. A change is done only when the whole suite passes.

| File | Covers |
|---|---|
| test_filters.py | Kalman target track (noise, misses, outliers), distance fusion, command ramp |
| test_explore.py | map, coverage planner, steering, breadcrumbs, drive-map image |
| test_vision.py | colour detector, light adaptation |
| test_nn.py / test_nn_camera.py | CPU neural net; OAK-D detection messages |
| test_search_sim.py | search, return home, Find dock, reverse limit, link loss (pause, then home; follow carries on), IR slowing, battery ETA/health, standby, SLAM correction, follow person (simulated room); `FAST=1 .ci/test.sh test_search_sim.py`: Fast map |
| test_ros_thread.py | one ROS thread: jobs, timeouts, STOP always gets through |
| test_runs.py / test_runs_more.py | runs on USB/RAM: atomic saves, order, carry-on, read-only/full stick |
| test_known_bugs.py / test_tester2.py / test_known_bugs2.py / test_tester3.py | regressions found by tester passes |
| test_bugs.py | /code-review of v1.1.0: homing keeps the run's checked floor, grid edge stops (run kept), resume after restart moves the SLAM frame back, empty VERSION |
| test_nav_maps.py | growing map (grid follows the robot past 10 m), saved floor map lined up by the dock, Nav2 hand-off with a fake action server (map frame, arrive, fail/refuse -> own driving, own command cancels) |
| test_stress.py | furnished room (legs the LiDAR half sees, a shoe only IR sees), search + return, with and without odometry drift: bumps, coverage, docks |

## Simulator (PC, by hand)

`.ci/demo.sh` → http://localhost:8000 and /drive (`.ci/demo.sh stop`). Simulated robot (`.ci/demo_robot.py`):
drivable base, furnished LiDAR room, IR sensors, ray-cast camera with an orange ball in the calibration square,
dock with an IR beam, battery, and real-world noise (LiDAR dropouts/strays, IR spikes, camera flicker/blur).

Check after UI or search changes: calibrate on the ball → back off → Search → "found it (~30 cm)"; drive at a wall
on /drive (IR arcs turn red, cm values drop); Undock → drive away → Find dock (IR) → docks. Undock → Follow person → follows the walking person ~1 m behind.
Neural net mode → pick a class → Search.

With the PC's SLAM + Nav2: `DEMO_DRIFT=1 .ci/demo.sh` (odometry drifts like the robot's), then `pc/slam.sh sim`
(own container `tbslam-sim` on ROS domain 42; the robot's is `tbslam` on domain 0). The page shows "SLAM: PC";
Search status says "driving with Nav2". `pc/slam.sh sim stop` mid-search → own driving takes over.
Start on PC button: `pc/helper.sh install localhost` (sim) or `pc/helper.sh install` (robot), press it while SLAM is off
→ a question on the PC's screen → Start opens a terminal with the container's log.

Macedonian page (branch legal): a new server.py message needs a line in `MK` / `RE` in index.html, else it shows in English.
Check: copy the `const CLS` .. `const tr` block into node and run `tr()` on the message.

## Robot test procedure

Deploy: `./deploy.sh <ip>` (backup, copy, restart, check), undo: `./deploy.sh <ip> --rollback`.
Watch: `journalctl -u tb4web -f` and the run's `log.txt` (health lines: load, memory, temperature, throttling).

- [ ] SSH key works (`ssh ubuntu@<ip>` without a password)
- [ ] (optional) baseline: old code, one search, note where it crashes
- [ ] deploy `experimental`; search past spot 4 with no crash; second search right after
- [ ] `setup_usb.sh` with a stick; reload the page mid-search → "Carry on run N" continues; dock/charge → carries on at 80 %
- [ ] drive page: sticker centred, IR arcs match reality; calibrate `IR_A` with a ruler at 5 / 10 / 20 cm
- [ ] battery drop-down shows real values (capacity, cell voltage, temperature, Pi supply)
- [ ] search stops 30 cm (± 5) from the ball: measure
- [ ] Find dock: blue band when the beam is heard; docks from ~2 m away and from behind an obstacle
- [ ] deploy `exp/filters`: compare stutter and lost targets with experimental; rollback if worse
- [ ] OAK-D NN (`setup_oakd_nn.sh --apply`, restarts turtlebot4): detections arrive, boxes line up
- [ ] pick class "cup" (or other) → Search finds a cup without calibration
- [ ] Follow person: walk away slowly, turn a corner, step out of view and back; STOP ends it
- [ ] `pc/slam.sh` running: drive a loop, badge SLAM: PC; stop it mid-drive → badge off, robot carries on
- [ ] chairs + table in the room: search doesn't drive between chair legs; return goes the way it came and docks
- [ ] Return from far without SLAM: when the beacon is heard it homes on it (status "dock beacon heard")
- [ ] Create 3 off Wi-Fi: `pc/slam.sh` → `pc/slam.sh log` shows "Managed nodes are active" after undock; on the PC
      `ros2 run tf2_ros tf2_echo odom base_link` gives values (FASTDDS_BUILTIN_TRANSPORTS=UDPv4, domain 0)
- [ ] Fast map: one quick turn per spot, map grows, search ends; drive page Reset sensors: IR comes back
