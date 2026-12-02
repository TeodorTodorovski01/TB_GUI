# TB_GUI

Web UI for a TurtleBot 4 (ROS 2 Jazzy): drive, colour + shape calibration, object search with simple mapping.

Runs on the robot from `/home/ubuntu/webui` via `tb4web.service` (`start.sh`). Page on port 8000, video/map streams on 8002.

## Robot-side setup this needs

- **Fast DDS over UDP**: `start.sh` sets `FASTDDS_BUILTIN_TRANSPORTS=UDPv4` (shared memory delivered no data on this Pi).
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

## Search

One 360° look-around per spot (none within 1 m of an earlier one in the same search). Then the LiDAR picks
the direction with the most not-yet-visited ground, and the robot drives as far as it is open (up to 3 m),
holding its heading. The camera watches ahead the whole time.

Map: LiDAR hits build up walls; every scan that sees *through* a cell wears it down, so a person who walked past
fades out in ~2 s once the robot looks there again. Bumper / cliff spots (LiDAR can't see them) stay until *Clear map*.

## Return to dock (breadcrumbs)

While off the dock the robot drops a crumb every 0.3 m (trail resets at each undock, cleared on dock). Coming back
near an older crumb cuts the loop (at crumb 30, back next to 12: trail becomes 0..12), unless the map shows a wall
between them. *Return to dock*, or
battery < 15% during a search, drives back: from each point it jumps to the crumb closest to the dock that has a
clear straight line on the map, stops ~0.6 m from the dock facing it, then runs the Create3 Dock action.

## Tests (run on the robot, they need OpenCV / ROS)

```
python3 test_vision.py && python3 test_nn.py && python3 test_explore.py && python3 test_search_sim.py
```
