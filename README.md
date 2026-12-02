# TB_GUI

Web UI for a TurtleBot 4 (ROS 2 Jazzy): drive, colour + shape calibration, object search with simple mapping.

Runs on the robot from `/home/ubuntu/webui` via `tb4web.service` (`start.sh`). Page on port 8000, video/map streams on 8002.

## Robot-side setup this needs

- **Fast DDS over UDP**: `start.sh` sets `FASTDDS_BUILTIN_TRANSPORTS=UDPv4` (shared memory delivered no data on this Pi).
- **Bumpers / cliffs / lifted**: uncomment `hazard_detection` and `kidnap_status` in
  `/opt/ros/jazzy/share/turtlebot4_bringup/config/republisher.yaml`, then `sudo systemctl restart turtlebot4`.
  An `apt upgrade` of `turtlebot4_bringup` resets this file. Original saved on the robot as `~/republisher.yaml.orig`.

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
python3 test_vision.py && python3 test_explore.py && python3 test_search_sim.py
```
