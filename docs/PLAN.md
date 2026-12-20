# Plan

**Goal:** TurtleBot 4 (Create3 + RPi 4, ROS 2 Jazzy) web UI that searches a room for a target (colour or neural net),
drives up to it, finds its way home (breadcrumbs or the dock's IR beacon), and survives crashes, bad Wi-Fi and
charging breaks. Runs on the robot (`tb4web.service`, port 8000).

## 2026-12-19: legal2 merged into main
All work from `nav-maps` and `legal2` (Macedonian UI, buzzer songs, Nav2 on PC with the odom / IR / cmd_vel relay,
Fast map, Reset sensors, `tbweb`) is now on `main`. Suite green. The robot runs this code (legal2 @ d6e990a + docs).
Still not done on the robot: a Nav2 drive test.

## State (2026-12-03)

Built and green in the PC container (`.ci/test.sh`), **none of it run on the real robot yet**:

| Feature | Branch | Robot-tested |
|---|---|---|
| One ROS thread (`Bot.call`): likely fix for the crash at search spot 3-4 | experimental | no |
| Runs on a USB stick, carry on after crash / reload / charge | experimental | no |
| Drive page: robot sticker, IR to scale in cm, map zoom, map in place of the Drive panel | experimental | no |
| Battery health drop-down | experimental | no |
| Search drives up to the target, stops 30 cm away (LiDAR + camera floor distance) | experimental | no |
| Find dock (IR beacon), blue band on the video while the beam is heard | experimental | no |
| Filters: Kalman target track, LiDAR+camera fusion, IR median, command ramp | exp/filters | no |
| OAK-D on-chip neural net (`setup_oakd_nn.sh`) | experimental | yes: 15 Hz detections |
| SLAM on the PC (`pc/slam.sh`), fallback to odometry | experimental2 | connects + corrects; no drive test yet |
| Pick a YOLO class (no calibration), Follow person (map routes round obstacles) | experimental2 | no (simulator only) |
| Return along the driven way + beacon homing; padded legs; IR in steering; side bump marks | main (v1.1.0) | no (stress sim) |
| Fixes from /code-review of v1.1.0 (homing keeps the run, grid edge, SLAM frame on resume) | bugs (not shipped) | no |
| Growing map: grid moves along near its edge (no 10 m limit) | nav-maps (not shipped) | no |
| Saved floor map (fixed walls, floor, driven floor) beside the runs, laid on a new run lined up by the dock | nav-maps (not shipped) | no |
| Nav2 on the PC (`pc/slam.sh` starts it with SLAM): search goals + the return's last crumb go to Nav2, own driving when it is missing / fails / stalls | nav-maps (not shipped) | no (simulator: completes goals, takeover works) |
| Start on PC button + `pc/helper.py` (question on the PC's screen, starts the container) | nav-maps (not shipped) | no (simulator) |
| Recording on the PC: a bag per search / return / follow in `~/tb_bags` (`pc/record.py`) | nav-maps (not shipped) | no (simulator) |
| Bigger YOLO on the PC (`pc/detect.sh`, container tbnn), preferred over the camera chip | nav-maps (not shipped) | no |
| Web UI in Macedonian (Cyrillic, `lang="mk"`) + flag of North Macedonia in the header (1:2, sun disc 1/7 of the length, #D82126 / #F8E92E). Server messages and the 80 YOLO class names are translated in the page (`tr()`, `CLS` in index.html); server.py stays English, an unknown message shows in English | legal (not shipped) | no (simulator: both pages checked) |
| Song picker (test): anthem, Internationale (fr.wikipedia score, public domain) + your own songs in songs.json (copy songs.example.json; [MIDI note, beats], bpm, times) on the Create 3 buzzer (/api/songs, /api/song?name=&play=1|0), same button stops | legal2 | sim: message published; robot: by ear |
| Standby badge: coat of arms of North Macedonia (`grb.png`, Wikimedia Commons, public domain) in FEEIT blue instead of the Skunk Works logo | legal2 (not shipped) | no (simulator) |
| Sharper LiDAR maps: main map drawn at 640 px (was 240, stretched by the browser), drive map at 800 px (was 500). Pi cost ~4x the PC's 5-7 ms per picture, only while a page shows it. Grid stays 10 cm (5 cm = 4x CPU on the Pi, every cell constant, old saved runs unreadable) | legal (not shipped) | no (simulator) |

## Design: nav-maps (2026-12-04)

- **Growing map**: `Map.recenter` shifts every layer when the robot is within `EDGE` (2 m) of the grid's edge; SIZE stays
  200 (Pi CPU). Odom points need nothing; homing's kept `seen` follows via `map.off`. The edge stop stays as a backstop.
- **Floor map**: `floor.npz` beside the runs (`runs.save_floor`, written with each run save when the dock pose is known):
  `static`, `free`, `visited` + grid origin + dock pose. A new run, once per server start, lays it on the live map with
  `Map.add_floor` (lined up by the dock; needs the dock pose or the robot on the dock). Stale walls clear like any
  static wall (CLEAR_SCANS looks through). Delete `floor.npz` to forget it.
- **Nav2**: PC container runs `navigation_launch.py` (no AMCL / map server: SLAM gives map->odom), TwistStamped on
  `/cmd_vel`. `Bot.nav2_go` sends the search goal / the return's last crumb as NavigateToPose in SLAM's map frame
  (`compose(slam_c0, goal)`); any own `drive()` cancels it (STOP, bump back-off, look-around, drive page). Not used
  without nav2_msgs on the robot, without SLAM, or for NAV2_OFF s after a failed / refused goal. Look-arounds, beacon
  homing, docking and follow stay ours.

- **Recording**: server publishes `/tbgui/state` (JSON, 1/s); `pc/record.py` in the SLAM container starts
  `ros2 bag record` (mcap, no camera unless BAG_CAMERA=1) while active, closes it with SIGINT 10 s after, keeps 30.
- **PC detection**: `pc/detect.py` (own image: YOLOv8m exported to ONNX in a throw-away stage, onnxruntime) reads
  `/api/frame?k=raw` (JPEG, ~5/s: less Wi-Fi than the raw ROS image) and publishes `/pc/nn/detections` in the camera
  chip's format (COCO80 ids, 416 frame). Server: `ext_dets` picks PC > camera chip > CPU. On the 250 x 250 preview a
  bigger model gains little; a higher-resolution camera topic is the real win (check on the robot).
- **Create 3 off Wi-Fi (2026-12-15)**: the base is only on the robot's USB link (192.168.186.2), so the PC sees none of
  its topics (`/odom`, odom TF, `/ir_intensity`): SLAM / Nav2 waited for `odom` forever. The server passes them on as
  `/tbgui/odom` (20/s, only while awake) and `/tbgui/ir_intensity` (10/s, only while IR is subscribed);
  `pc/slam_relay.py` (ODOM_TF=1, real robot only) makes the odom -> base_link TF from it with the robot's stamps; Nav2
  uses `/tbgui/odom` and starts only once odometry flows (robot asleep on the dock: it waits). The way back too: collision_monitor
  outputs `/tbgui/cmd_vel`, the server passes it to `/cmd_vel` only while its own Nav2 goal runs (0.5 s gap: one stop). Never republish them as
  `/odom` / `/ir_intensity` from the PC: the robot would get them back.
- **Fast map** button (`/api/search?fast=1`, also switches a running search): each look-around is one turn at
  FAST_TURN 1 rad/s, no holding still, all frames count as checked. Sim: 192 s vs 367 s, 94 % floor checked; blurred
  frames may miss small targets. **Reset sensors** on the drive page (`/api/sensreset`): IR + odom re-subscribed.
- **tbweb** (robot, `~/bin/tbweb`, linked by deploy.sh): `tbweb stop | start | restart | status | log` over ssh (sudo
  password). deploy.sh restarts without sudo: it kills server.py and start.sh's loop starts the new one.
- Robot check 2026-12-15 (d6e990a): PC gets /tbgui/odom ~7-20/s, ~80 ms late; Nav2 "Managed nodes are active";
  costmaps still drop ~6 % of scans ("earlier than all the data in the transform cache"). No Nav2 drive test yet.

- 2026-12-20: README screenshots from the PC simulator (`docs/img/`).

## Next steps

1. SSH key on the robot (`ssh-copy-id ubuntu@<ip>`).
2. Robot test day: [TESTING.md](TESTING.md#robot-test-procedure), in order.
3. Merge `exp/filters` into `experimental` if it beats it on the robot.
4. SLAM drive test (map quality), then Nav2 on the PC driving the search's goals, same fallback.
5. Last resort if the Pi still struggles: web hosting on the PC (port 9000), robot only runs ROS.

## Open bugs / risks

- **Clock sync PC <-> robot** (not done): SLAM, Nav2 and bags match by timestamp; clocks apart -> "extrapolation" errors
  that look like Nav2 bugs. Check `date` on both before the first Nav2 drive; chrony on the robot from the PC.
- Nav2 on the real robot: untested. In the simulator it sometimes stalls turning round near the dock (no reversing);
  NAV2_STALL / its progress checker hand back to our own driving.

- **2026-12-03 robot crash**: `corrupted size vs. prev_size` (heap corruption) 2 s after STOP while the drive map
  rendered, with the single ROS thread already in. Suspect: OpenCV/numpy on shared state from web threads and the ROS
  thread at once -> one `Bot.cv` lock now (unproven). Next crash: get the apport core (/var/crash) for a native trace.
- Fixed: server stayed half-alive after SIGTERM (ROS dead, web holding port 8000) -> process now exits with the ROS thread.

- Robot: logind RemoveIPC wipes `/dev/shm/tb_runs` (RAM runs) when the last ubuntu login ends; runs.root() now re-creates
  it at once, but RAM runs are lost then. Use the USB stick, or `sudo loginctl enable-linger ubuntu`.
- `deploy.sh` restart needs sudo with a password: add a NOPASSWD rule for `systemctl restart/kill tb4web`.

- Crash at search spot 3-4: fix untested on the robot.
- `IR_A` = 10.9 is a guess: calibrate with a ruler (wall at 5 / 10 / 20 cm).
- Camera distance assumes a level camera and a target on the floor.
- Real dock IR opcodes, `dock_visible` and Dock action range unverified.
- OAK-D NN topic, model and box scale unverified.
- Filter tuning (missed frames ridden out, ramp limits) only tuned in the simulator.
- `DMAP_BACK` (server.py) must equal `BACK` (index.html).
- Follow person: something between the robot and the person (LiDAR reads it) makes it wait, by design; it can't
  tell two people apart beyond "nearest to where it was".
