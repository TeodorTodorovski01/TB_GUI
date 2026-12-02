#!/bin/bash
# One time on the robot, with the USB stick plugged in: sudo ./setup_usb.sh [partition, e.g. /dev/sda1]
# Mounts the stick at /mnt/tbusb for the search runs (runs.py), by UUID in /etc/fstab:
#   nofail = boots fine without it, x-systemd.automount = can be plugged in later. Never formats anything.
set -e
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
DEV=$1
if [ -z "$DEV" ]; then  # first partition with a filesystem on a USB disk
  for d in $(lsblk -dprno NAME,TRAN | awk '$2=="usb"{print $1}'); do
    DEV=$(lsblk -prno NAME,FSTYPE "$d" | awk '$2!=""{print $1; exit}'); [ -n "$DEV" ] && break
  done
fi
[ -b "$DEV" ] || { echo "no USB stick with a filesystem found. lsblk:"; lsblk -o NAME,TRAN,SIZE,FSTYPE,LABEL; \
  echo "blank stick? format it yourself, e.g.: sudo mkfs.ext4 -L TBRUNS /dev/sdX1  (ext4 survives power cuts best)"; exit 1; }
FS=$(lsblk -no FSTYPE "$DEV"); UUID=$(lsblk -no UUID "$DEV")
case $FS in vfat|exfat|ntfs) OPTS=",uid=1000,gid=1000,umask=022" ;; *) OPTS="" ;; esac
LINE="UUID=$UUID /mnt/tbusb $FS nofail,noatime,x-systemd.automount,x-systemd.device-timeout=5$OPTS 0 0"
echo "stick: $DEV ($FS, $(lsblk -no SIZE "$DEV"), label $(lsblk -no LABEL "$DEV"))"
cp -n /etc/fstab /etc/fstab.before-tbusb
sed -i '\| /mnt/tbusb |d' /etc/fstab && echo "$LINE" >> /etc/fstab
mkdir -p /mnt/tbusb
systemctl daemon-reload && systemctl restart mnt-tbusb.automount
mkdir -p /mnt/tbusb/runs && chown ubuntu:ubuntu /mnt/tbusb/runs
findmnt /mnt/tbusb | tail -n +2 && echo "ok: runs go to /mnt/tbusb/runs (undo: sudo cp /etc/fstab.before-tbusb /etc/fstab)"
