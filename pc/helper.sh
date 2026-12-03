#!/bin/bash
# The robot page's "Start on PC" button: this PC asks you, then starts SLAM + Nav2.
#   pc/helper.sh install [robot ip]   run pc/helper.py at every login (systemd user service), starts it now
#   pc/helper.sh uninstall            remove it          pc/helper.sh log   its log
cd "$(dirname "$0")" || exit 1
U=~/.config/systemd/user/tbgui-helper.service
case "$1" in
  install)
    mkdir -p "$(dirname $U)"
    printf '[Unit]\nDescription=TurtleBot web UI: Start on PC button\nAfter=graphical-session.target\n\n[Service]\nExecStart=/usr/bin/python3 %s %s\nRestart=always\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n' \
      "$PWD/helper.py" "${2:-192.168.110.160}" > $U
    systemctl --user daemon-reload && systemctl --user enable --now tbgui-helper && echo "installed: press Start on PC on the robot page" ;;
  uninstall) systemctl --user disable --now tbgui-helper; rm -f $U; systemctl --user daemon-reload; echo removed ;;
  log) exec journalctl --user -u tbgui-helper -n 30 ;;
  *) echo "pc/helper.sh install [robot ip] | uninstall | log" ;;
esac
