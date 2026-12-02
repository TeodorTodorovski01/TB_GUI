# TB_GUI

Web UI for a TurtleBot 4 (ROS 2 Jazzy): drive, colour + shape calibration, object search with simple mapping.

Runs on the robot from `/home/ubuntu/webui` via `tb4web.service` (`start.sh`). Page on port 8000, pictures (camera, mask,
maps) on 8002 so they never use up the browser's connections that STOP needs.

## Robot-side setup this needs

- **Fast DDS over UDP**: `start.sh` sets `FASTDDS_BUILTIN_TRANSPORTS=UDPv4` (shared memory delivered no data on this Pi).
- **Camera 15 fps**: `i_fps: 15.0` in `oakd_pro.yaml` (was 30; nothing here needs more, and every frame costs CPU
  in the camera driver and in `server.py` just to receive). Old file: `oakd_pro.yaml.30fps`.
- **Camera auto exposure**: `r_set_man_exposure: false` in
  `/opt/ros/jazzy/share/turtlebot4_bringup/config/oakd_pro.yaml` (was fixed 33 ms / ISO 1600, washed out in bright
  rooms; that version saved next to it as `oakd_pro.yaml.manual-exposure`). Also reset by an `apt upgrade`.
- **Bumpers / cliffs / lifted / IR sensors**: uncomment `hazard_detection`, `kidnap_status` and `ir_intensity` in
  `/opt/ros/jazzy/share/turtlebot4_bringup/config/republisher.yaml`, then `sudo systemctl restart turtlebot4`.
  An `apt upgrade` of `turtlebot4_bringup` resets this file. Original saved on the robot as `~/republisher.yaml.orig`.

## Drive page (`/drive`, *Drive mode* button)

Camera at 2x in its true 1:1 shape (the preview is the centre square of the 16:9 picture, ~42 deg wide), the
Create3's 7 IR proximity sensors left / right of it, bump / cliff per side, and a LiDAR map with the robot in the
centre facing up (live LiDAR points, walls, breadcrumbs, 1 m / 2 m rings). Openings the LiDAR sees between two
objects that are narrower than the robot + 5 cm (39 cm) and at least 20 cm wide get a red line with the width, on
the map and projected onto the video (pinhole camera from the spec FOV and the URDF camera pose).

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

Name a calibration and *Save* it: it goes into the Colour or Neural-net table (`targets.json` on the robot);
*Load* makes it active again, no recalibration. The active target (either mode) is kept in `colors.json`.

## Search (coverage)

1. Every frame marks the floor the camera covers (42 deg, out to 1.5 m, stopping at walls) as *checked* (green on
   the map); the LiDAR marks floor that exists (grey).
2. At a spot: one 360 deg look-around.
3. Plan: a grid search from the robot (keeping 20 cm from walls, never through unknown cells) gives the driving
   distance to every reachable spot. ~25 spread-out candidates with the most unchecked floor around them are
   scored by what a look-around there would really see (same wall-stopped rays as step 1), minus 1 m2 per metre of
   driving. Best one wins; the path is cut down to its corners (green line on the map).
4. Drive there (turn in place, then drive with heading correction). Blocked by the LiDAR or stuck: re-plan
   (the obstacle is on the map now); blocked twice at the same spot: it's marked like a bump.
5. Nothing reachable left with more than 0.3 m2 unchecked: "searched everywhere - not found", return to the dock.

Sim (4 x 4 m room): done in ~2 min, 5 look-arounds, 92 % of the floor checked, then docks. One plan on a 100 m2
room: ~70 ms on the Pi.

## Return to dock (breadcrumbs)

While off the dock the robot drops a crumb every 0.3 m (trail resets at each undock, cleared on dock). Coming back
near an older crumb cuts the loop (at crumb 30, back next to 12: trail becomes 0..12), unless the map shows a wall
between them. *Return to dock*, or
battery < 15% during a search, drives back: from each point it jumps to the crumb closest to the dock that has a
clear straight line on the map, stops ~0.6 m from the dock facing it, then runs the Create3 Dock action.

## Efficiency and bad Wi-Fi

Measured with the main page open in NN mode: `server.py` 235 % -> 89 % CPU, Pi idle 5 % -> 43 %.
- Pictures: the page asks for one JPEG at a time per view (next one when the last arrived; lost ones are asked for
  again after 3 s; nothing while the tab is hidden). The server draws each picture once per `RENDER_DT` however many
  viewers there are; maps at 5/s. Colour detection runs once per frame for search and view together.
- Every page request times out after 2.5 s, so hung requests can't block STOP. HTTP keep-alive.
- Lost connection to the page (no `/api/info` poll for 2 s): search / return **pause** (robot stands still) and carry
  on when the page is back; stopped only after 60 s.
- Neural net: only while searching (flat out) or while someone watches the camera view (1/s); model loaded on first
  use; 2 OpenCV threads.
- IR sensors (59 msgs/s, ~18 % CPU just to receive) subscribed only while the drive page is open.
- Map update traces free space to 5 m in 10 cm steps (12 -> 8 ms per scan). `web_video_server` (port 8081) no longer
  started: the page doesn't use it.
- Search status changes are logged: `journalctl -u tb4web | grep web_ui` shows what a search did.

## Crashes

`start.sh` restarts `server.py` if it dies (~9 s). It runs with `-X faulthandler`, so a crash inside C code
(OpenCV / ROS; one `malloc(): invalid next size` abort seen) prints every thread's Python stack to
`journalctl -u tb4web`.

## Tests (run on the robot, they need OpenCV / ROS)

```
python3 test_vision.py && python3 test_nn.py && python3 test_explore.py && python3 test_search_sim.py
```
