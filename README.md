# TB_GUI

Web UI for a TurtleBot 4 (ROS 2 Jazzy): drive, colour + shape calibration, object search with simple mapping.

Runs on the robot from `/home/ubuntu/webui` via `tb4web.service` (`start.sh`). Page on port 8000, pictures (camera, mask,
maps) on 8002 so they never use up the browser's connections that STOP needs.

## Screenshots (PC simulator)

Taken from the built-in simulator (`.ci/demo.sh`: simulated base, LiDAR room, IR, ray-cast camera with an orange ball,
dock), not from the real robot. The UI is in Macedonian.

**Search: the colour search found the orange ball.** Red box on the camera; map: white = walls, green = checked by the
camera, yellow dots = breadcrumbs, red dot = robot.

![Search found the ball](docs/img/search_found.jpg)

**Return to dock: the robot hears the dock's IR beam and turns to find it.**

![Return to dock](docs/img/return_home.jpg)

**Drive page (`/drive`):** camera, IR and bump readings on both sides, local map (2-6 m zoom), buttons for dock, sleep,
return, find dock, follow person and reset sensors.

![Drive page](docs/img/drive_page.jpg)

**Standby on the dock:** LiDAR off, camera not used, so it charges faster.

![Standby](docs/img/standby.jpg)

Run it yourself (needs podman and the test image: `podman build -t tbgui-test .ci` once; ports 8000 and 8002 must be free):

```bash
.ci/demo.sh          # then open http://localhost:8000 and http://localhost:8000/drive
.ci/demo.sh stop
```

## Robot-side setup this needs

- **Fast DDS over UDP**: `start.sh` sets `FASTDDS_BUILTIN_TRANSPORTS=UDPv4` (shared memory delivered no data on this Pi).
- **Camera 15 fps**: `i_fps: 15.0` in `oakd_pro.yaml` (was 30; nothing here needs more, and every frame costs CPU
  in the camera driver and in `server.py` just to receive). Old file: `oakd_pro.yaml.30fps`.
- **Camera auto exposure**: `r_set_man_exposure: false` in
  `/opt/ros/jazzy/share/turtlebot4_bringup/config/oakd_pro.yaml` (was fixed 33 ms / ISO 1600, washed out in bright
  rooms; that version saved next to it as `oakd_pro.yaml.manual-exposure`). Also reset by an `apt upgrade`.
- **Bumpers / cliffs / lifted / IR sensors / dock beacon**: uncomment `hazard_detection`, `kidnap_status`, `ir_intensity`
  and `ir_opcode` (Find dock) in
  `/opt/ros/jazzy/share/turtlebot4_bringup/config/republisher.yaml`, then `sudo systemctl restart turtlebot4`.
  An `apt upgrade` of `turtlebot4_bringup` resets this file. Original saved on the robot as `~/republisher.yaml.orig`.

## Drive page (`/drive`, *Drive mode* button)

Camera at 2x in its true 1:1 shape (the preview is the centre square of the 16:9 picture, ~42 deg wide), the
Create3's 7 IR proximity sensors left / right of it, bump / cliff per side, and a LiDAR map with the robot in the
centre facing up (live LiDAR points, walls, breadcrumbs, 1 m / 2 m rings). Openings the LiDAR sees between two
objects that are narrower than the robot + 5 cm (39 cm) and at least 20 cm wide get a red line with the width, on
the map and projected onto the video (pinhole camera from the spec FOV and the URDF camera pose).

The robot in the middle of the map is a TurtleBot 4 sticker (`robot.svg`, drawn by hand) at true size, with the 7 IR
sensors where they sit on the bumper (bearings measured on this robot, 15.4 cm out as in the Create3 URDF) shown as a
car's parking display: 4 arcs per sensor light up from the outside in, green (IR >= 150) / yellow (500) / orange (900)
/ red (1500, the value the search marks as an obstacle), with the raw value next to them. The page draws them on top
of the map image (no Pi CPU), updated 4 times a second. Zoom buttons: 2 / 3 / 4 / 6 m across (default 3 m, remembered
by the browser); the server draws and caches each zoom separately.

Reverse limit: the Create3's own limit is off (`safety_override: "backup_only"` in its web page at 192.168.186.2,
*ROS 2 Parameters File*; the node key must include the namespace: `/_do_not_use/motion_control:`). The Pi can't toggle
it (the republisher can't forward parameter services; adding them crash-loops it), so `server.py` limits reversing to
10 cm without driving forward everywhere except manual driving with the drive page open. Original Create3 file:
`~/create3_params.before-drive.yaml` on the robot. After a Create3 app restart, odom can take several minutes to
come back (the base boots slowly).

## Light adaptation

The camera auto-exposes and auto white-balances; the driver doesn't publish the exposure/ISO it picked, so the
robot measures the result in the picture (`vision.Light`, smoothed over ~1 s):
- **Colour cast**: the least coloured 30 % of the picture (walls, floor) should be grey; the gains that make it grey
  are applied to every frame (grey-world white balance). Close-ups that fill the view don't move it.
- **Brightness**: scene median brightness vs the one saved at calibration (`ref_v`) scales the colour mode's
  brightness band (x0.5..2); a brighter, washed-out picture also lowers the colour-strength minimum (not below 45).

The page shows both live under *Find object*. Calibrations from before this have no `ref_v`: no brightness scaling
until recalibrated.

## Detection modes and saved targets

- **Colour** (`vision.py`): colour band + shape from the 4 calibration shots. Fast, works on small / far objects.
- **Neural net** (`nn.py`): SSD MobileNet v3 (COCO, 80 everyday objects, `models/`) on the CPU via OpenCV dnn,
  ~0.3 s a frame on 2 cores, only while NN mode is in use. Calibration learns which object class it is
  (e.g. sports ball / orange) and its colour mix, so it picks your object over others of the same kind.
  Only finds things COCO knows, and needs the object reasonably big in the 250 px preview.
- **Pick a class** (Neural net mode, list + *Use this class*): search for *any* object of one of the 80 classes the
  net already knows (cup, chair, sports ball ...), no calibration shots. Calibrate instead to find *your* object.

## Follow person

*Follow person* (main page and drive page, undocked): the neural net (camera chip, else CPU) finds people; the robot
takes the biggest, then stays with the one nearest to where it was. It turns to keep them centred and drives to stay
~1 m away (LiDAR toward them, at most 0.3 m/s, IR slows it); closer than that it stands still (never backs away).
Something between them (a chair: the LiDAR reads closer than their feet in the picture, or the map line to them is
blocked), a bump, or out of sight: it plans a route on the map (SLAM-corrected when `pc/slam.sh` runs) to their spot and
drives round; out of sight it goes to where they were last seen first. Then: turns toward where they went; 10 s: stops. STOP or any drive key ends
it; bumps back it off. In `.ci/demo.sh` a simulated person walks a loop to try it.

## SLAM on the PC (optional)

`pc/slam.sh` (same Wi-Fi as the robot; `stop`, `log`): slam_toolbox in a container on the PC corrects the odometry
drift; a relay sends the robot only `map -> odom` (`/slam/map_odom`, 5/s). The page badge shows *SLAM: PC* / *off*.
Without the PC (3 s silence) the robot keeps the last correction and runs on its own odometry; when the PC comes back
it re-anchors, so the pose never jumps.

### Neural net on the camera chip (OAK-D Myriad X)

`setup_oakd_nn.sh` (on the robot) turns on depthai_ros_driver's on-camera detector: YOLOv4-tiny COCO
(`camera.i_nn_type: rgb`, `nn.i_nn_config_path: depthai_ros_driver/yolo`; the blob comes from the
`depthai_examples` package). It publishes `vision_msgs/Detection2DArray` on `/oakd/nn/detections` (class_id =
COCO-80 index, boxes in 416x416 NN pixels; `nn.from_camera` maps both to the CPU net's ids and the 250 px preview).
NN mode then uses those (no Pi CPU) whenever they are fresh (< 1 s), calibration too; otherwise it falls back to the
CPU net by itself. The page's light line says which: *neural net on the camera chip / the Pi CPU*.

```
./setup_oakd_nn.sh               # dry run: checks the model is there, shows the yaml change
sudo ./setup_oakd_nn.sh --apply  # backup (oakd_pro.yaml.before-nn), write, restart turtlebot4, check the topic
sudo ./setup_oakd_nn.sh --revert # back to the backup
```

Check on the robot after `--apply` (written from the driver's source, not tried yet):
- `/oakd/nn/detections` publishes (else `ros2 topic list | grep nn` for the real name -> `CAM_NN_TOPIC` in server.py)
- a box on the camera view sits on the object (else the box scale is off -> `nn.CAM_NN_SIZE`)
- preview still ~15/s, `/odom` comes back after the restart
- saved NN targets learned with the CPU net may need recalibrating (YOLO may name the object differently)

Name a calibration and *Save* it: it goes into the Colour or Neural-net table (`targets.json` on the robot);
*Load* makes it active again, no recalibration. The active target (either mode) is kept in `colors.json`.

## Search (coverage)

1. Every frame marks the floor the camera covers (42 deg, out to **1.0 m**, stopping at walls) as *checked* (green on
   the map); the LiDAR marks floor that exists (grey).
2. At a spot: one 360 deg look-around.
3. Plan (~70 ms): a grid search from the robot (20 cm from walls, never through unknown cells) gives the driving
   distance to every reachable spot. Spread-out candidates with the most unchecked floor are scored by what a
   look-around there would really see (wall-stopped rays), minus 1 m2 per metre of driving. Only spots within
   **3 m of driving**, unless nothing near is worth it. The path is cut down to its corners (green line).
4. Drive there (see Movement). **The goal stays until reached** - no switching to a "better" spot on the way. The
   route only changes when it is blocked: checked against the map every 1 s, or nothing open for 3 s, or no
   progress for 15 s -> new route to the same goal. Unreachable, or the 3rd re-route: goal banned for 60 s, new plan.
5. Nothing reachable left with more than 0.3 m2 unchecked: "searched everywhere - not found", return to the dock.

Sim (4 x 4 m room with a box, a half wall, a person walking across): 12 look-arounds, 11 goals, 12 plans, 93 %
checked in ~4.5 min, no bumps. Earlier versions re-planned 311 times in 3 min standing still (facing a wall), then
switched goal every 2 s (map flicker + dropping goals the camera had seen on the way).

## Map memory: people fade, furniture stays

Two layers, like the short/long-term costmaps in real robots:
- **Now** (orange on the map): what the LiDAR hits; each clear look through a cell takes it back down, so a person
  walking by is gone ~2 s after they left.
- **Fixed** (white): a cell occupied ~4 s in a row (30 scans) becomes permanent - chair, table, wall. Remembered out
  of LiDAR range and out of sight; only removed after ~5 s of clear looks through it (40 scans), e.g. a chair that
  was moved, or a person who stood still and then left. Bump / cliff / very close IR spots are permanent too.

## Movement (search and return)

`go_to()` drives to the next waypoint like a simple local planner:
- **Live LiDAR steering**: picks the open direction (35 cm free in a corridor 44 cm wide) closest to the waypoint,
  up to 120 deg off. Handles what the map doesn't have yet (people, a chair moved) without stopping. Remembers its
  choice, so it commits to one side of an obstacle instead of dithering left/right.
- Curves while driving; turns on the spot only for turns over ~45 deg. Slows down as space ahead shrinks.
- **IR sensors** (7 at the front, like a Roomba light bumper): front ones slow it down near things, all of them push
  the steering away from the closer side; a very close reading (low things under the LiDAR) is marked on the map.
- Nothing open: "blocked" -> the caller waits 3 s, then picks another goal / crumb.

## Return to dock (the way it knows, then the beacon)

While off the dock the robot drops a crumb every 0.3 m (trail resets at each undock, cleared on dock). *Return to
dock*, or battery < 15% during a search, drives to the last crumb before the dock along **the way it has driven**:
a map route where driven floor costs 1 and floor it only saw costs 5 (`explore.route_known`) - getting home matters,
not the time. Re-planned every 2 s, so new obstacles and bumps (marked on the side that was hit) are avoided; no
route on the map -> crumb by crumb as before. **The dock's IR beacon heard on the way: it homes on it** (Find
dock's beam homing), since odometry drift can't move the beacon. At the end: the Create3 sees the dock -> Dock
action; it doesn't (drift) -> looks for the beacon. No progress for 40 s -> looks for the beacon too.

## Thin legs, low things, IR

Chair / table legs are 2-3 cm: the LiDAR sees them only in some scans and the bumper hits them. For driving the map
(`nav_walls`) keeps cells hit in the last ~2.5 s and pads small blobs (legs, poles) by a cell, so a chair's legs
close up into one block (a table's long side stays open). The live steering avoids LiDAR points **plus IR hits**
(bumper height: low things the LiDAR misses) plus padded legs and bump marks near it; the padding is soft - boxed in
by it, it steers on what LiDAR + IR see, and plans ignore it to get out of a pocket.
`test_stress.py`: furnished room (table, 5 chairs, coffee table, desk, couch, lamp, a shoe only IR sees), whole search
+ return, with and without odometry drift: 0 bumps, docks both times (old code: 4 bumps home / stuck 4.6 m away).

## Find dock (IR beacon)

*Find dock (IR)* (main page and drive page) is the same coverage search, but the target is the dock's IR beam
(`/ir_opcode`, no camera or calibration needed). While the robot hears the beam, the camera picture gets a dark blue
band at the bottom. Heard on the omni receiver: it turns until the front receiver hears it (dock straight ahead),
plans a route on the map to just before the first wall on that line and drives it around obstacles (LiDAR + IR),
re-aiming every 2 s. Close (force field, or `/dock_status` dock_visible) and facing it: the Create3 Dock action
docks. Beam lost for 8 s, 20 s of turning, or 15 s without progress: it explores on. Its runs are saved like any
search (target `home:dock`), but never carried on: Find dock always starts a fresh run.

PC preview with a simulated robot (dock with IR beam, LiDAR room, ball, IR sensors, battery): `.ci/demo.sh`.

## Runs (USB stick): carry on after a crash, a page reload or a charge

Every search is a run folder on the USB stick (not the SD card): `/mnt/tbusb/runs/run_001`, `run_002`, ...
`meta.json` (target), `state.npz` (map, look-around spots, breadcrumbs, dock pose; saved every 30 s, at every spot
and every stop, written atomically in the background), `log.txt` (what it did + health: load, memory, temperature,
power throttling - read it after a crash), `end.json` (the run is over).

- **Over** (end.json): found it, STOP pressed while searching, or searched everywhere.
- **Not over**: server crash, page lost, stuck, lifted, battery low. Search then says **Carry on run 3** (same target
  only); **New run** starts fresh. After a server crash the map and breadcrumbs come back as they were.
- **Battery low**: goes home; at 80 % (`RESUME_AT`), docked, page open, it says so for 10 s (STOP cancels), undocks
  and carries on. The map is moved from the old dock pose to the new one (odometry drift / base restart).
- No stick: runs are kept in RAM (`/dev/shm/tb_runs`): survive a server crash, not a reboot. The page says so.
- Setup, once, stick plugged in: `sudo ./setup_usb.sh` (fstab by UUID, automount, never formats; ext4 best).

## One ROS thread

Only the ROS thread (rclpy.spin) touches rclpy and the robot state; web requests hand their work over with
`Bot.call()` (queue + guard condition). Creating/destroying subscriptions and sending goals from web threads while
the executor waited is the likely cause of the `malloc()` crashes that restarted server.py mid-search.

## Efficiency and bad Wi-Fi

Measured with the main page open in NN mode: `server.py` 235 % -> 89 % CPU, Pi idle 5 % -> 43 %.
- Pictures: the page asks for one JPEG at a time per view (next one when the last arrived; lost ones are asked for
  again after 3 s; nothing while the tab is hidden). The server draws each picture once per `RENDER_DT` however many
  viewers there are; maps at 5/s. Colour detection runs once per frame for search and view together.
- Every page request times out after 2.5 s, so hung requests can't block STOP. HTTP keep-alive.
- Lost connection to the page (no `/api/info` poll for 2 s): a search **pauses** (robot stands still) and carries on
  if the page is back within 10 s; after that it **goes home and docks** by the breadcrumbs (the run stays unfinished:
  Carry on later). Return to dock and Find dock keep going. **Follow person keeps following** (keeps ~1 m, stands
  still if the person comes closer - never backs up; stops after losing the person for 10 s).
- Neural net: only while searching (flat out) or while someone watches the camera view (1/s); model loaded on first
  use; 2 OpenCV threads.
- IR sensors (59 msgs/s, ~18 % CPU just to receive) subscribed only while the drive page is open.
- Map update traces free space to 5 m in 10 cm steps (12 -> 8 ms per scan). `web_video_server` (port 8081) no longer
  started: the page doesn't use it.
- Search status changes are logged: `journalctl -u tb4web | grep web_ui` shows what a search did.

## Standby while charging

On the dock it **sleeps**: right when it docks (and when the server starts on the dock), and again 60 s after the
last thing done on the page. Asleep:
- LiDAR motor off (`/stop_motor`), camera frames and odometry not taken in, map picture redrawn every 5 s only
- Pi CPU governor `powersave` (600 MHz) via `/usr/local/bin/tb4-cpufreq` (root helper, accepts only
  `powersave|ondemand`) + `/etc/sudoers.d/tb4web` (`ubuntu ALL=(root) NOPASSWD: /usr/local/bin/tb4-cpufreq`).
  `server.py` sets `ondemand` at start, so a crash while asleep can't leave it slow
The web server keeps running: purple *Standby - Wake* badge, STANDBY picture instead of the camera. *Wake* or any
action (Undock, Calibrate, Search, Drive, settings) wakes it; LiDAR back in a few seconds. Off the dock it is always
awake (also when undocked with the Create3 button).

Also off for good: **TurtleBot 4 diagnostics** (`TURTLEBOT4_DIAGNOSTICS="0"` in `/etc/turtlebot4/setup.bash`, old
file `setup.bash.diagnostics-on`): 36 % of a core, only for the TB4 health monitor, not used here.

Measured on the dock (battery current, ~1 min averages, the reading is noisy): awake +0.39 A into the battery,
asleep +0.49 A (~25 % faster charging); web server 20 % -> 11 % CPU asleep.

Not done: `/oakd/stop_camera` - on this robot the call never returns and `start_camera` then hangs, so the camera is
gone until `sudo systemctl restart turtlebot4`. The camera stays powered; nobody reads it.

## Crashes

`start.sh` restarts `server.py` if it dies (~9 s). It runs with `-X faulthandler`, so a crash inside C code
(OpenCV / ROS; one `malloc(): invalid next size` abort seen) prints every thread's Python stack to
`journalctl -u tb4web`.

## Tests

Plan and state: [docs/PLAN.md](docs/PLAN.md). Test list, simulator and robot test checklist: [docs/TESTING.md](docs/TESTING.md).

On the PC (robot-like container: ROS Jazzy, OpenCV 4.6): `podman build -t tbgui-test .ci` once, then `.ci/test.sh`.
Deploy from the PC: `./deploy.sh [robot ip]` (backup, copy, restart, check); `./deploy.sh [ip] --rollback` undoes it.

## Tests (run on the robot, they need OpenCV / ROS)

```
python3 test_vision.py && python3 test_nn.py && python3 test_nn_camera.py && python3 test_explore.py && python3 test_search_sim.py
```
