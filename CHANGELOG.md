# Changelog

## 1.2.0 "Party" (2026-12-19)

**Interface**
- Web UI in Macedonian (Cyrillic) with the flag of North Macedonia; server messages and YOLO classes translated.
- Standby badge with the coat of arms of North Macedonia.
- Robot buzzer: national anthem (all 3 verses), song picker with own songs from `songs.json`
  (`pc/mp3song.py` turns an audio file into a buzzer song), the Internationale built in.

**Maps and navigation**
- Growing map and saved floor map; sharper LiDAR map pictures.
- SLAM and Nav2 on the PC, with a **Start on PC** button; Nav2 hand-off from the robot.
- Works with the Create 3 on USB only: the robot relays odometry, IR and Nav2 velocity commands via `/tbgui/*`.
- Nav2 collision monitor tuned for Wi-Fi odometry lag.
- **Fast map** (quick look-arounds) and **Reset sensors** on the drive page.
- Return to dock: follows the breadcrumbs first, the dock beacon only after the last crumb.

**PC tools**
- Bag recording on the PC (`~/tb_bags`), YOLOv8s detection on the PC (~0.5 s/frame).
- Simulator works with SLAM on the PC.

**Robot ops**
- `tbweb stop|start` over SSH; `deploy.sh` restarts without sudo.
- Fixes from the `/code-review` pass on 1.1.0.

**Not yet tested on the robot:** a full Nav2 drive. Kalman filters / sensor fusion stay on branch `exp/filters`.

## 1.1.0 (2026-12-03)

Single ROS thread (crash fix), USB run storage, drive HUD, Find dock, follow person, SLAM on the PC, return by known route + beacon homing.

## 1.0.0

First tagged version.
