#!/bin/bash
# From the PC: back up the robot's web UI, copy this version, restart it, check it answers.
#   ./deploy.sh [robot ip]          ./deploy.sh [robot ip] --rollback   (puts the newest backup back)
set -e
IP=${1:-192.168.110.160}; H=ubuntu@$IP
cd "$(dirname "$0")"
if [ "$2" = --rollback ]; then
  ssh $H 'B=$(ls -d ~/webui.prev-* | tail -1); echo "restoring $B"; rm -rf ~/webui && cp -a "$B" ~/webui'
else
  ssh $H 'cp -a ~/webui ~/webui.prev-$(date +%Y%m%d-%H%M%S) && ls -d ~/webui.prev-* | head -n -5 | xargs -r rm -rf'  # keep 5
  # what the page title shows: branch @ commit (+ '*' if there are uncommitted changes), deploy time
  echo "$(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- . || echo '*') ($(date +%m-%d\ %H:%M))" > version.txt
  scp -q version.txt VERSION server.py explore.py vision.py nn.py runs.py $(ls filters.py 2>/dev/null) index.html tbweb robot.svg grb.png $(ls songs.json 2>/dev/null) start.sh setup_usb.sh setup_oakd_nn.sh $H:webui/
fi
ssh $H 'chmod +x ~/webui/tbweb; mkdir -p ~/bin; ln -sf ~/webui/tbweb ~/bin/tbweb'  # ssh: tbweb stop / start
# no sudo: start.sh's loop starts the new server.py in 2 s (a changed start.sh needs: ssh in, tbweb restart)
ssh $H 'pkill -KILL -f /home/ubuntu/webui/server.py' || echo "server.py wasn't running - ssh in: tbweb start"
for i in $(seq 20); do curl -s -m2 "http://$IP:8000/api/info" | grep -q status && { echo "up: http://$IP:8000"; exit 0; }; sleep 2; done
echo "not answering - see: ssh $H journalctl -u tb4web -n 50"; exit 1
