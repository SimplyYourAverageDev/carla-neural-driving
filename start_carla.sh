#!/bin/bash
# One CARLA 1.0 server (simulates + renders, Epic quality, off-screen) on port 2000.
# Unreal refuses to run as root, hence the `carla` user; Vulkan goes through the EGL ICD.
pkill -9 -f "Binaries/Linux/CarlaUnrea[l]"; sleep 3
C='export XDG_RUNTIME_DIR=/tmp/xdg-carla VK_ICD_FILENAMES=/root/vk/nvidia_egl.json; mkdir -p /tmp/xdg-carla; cd /root/carla/Carla-1.0-Linux-Shipping;'
su carla -c "$C nohup ./CarlaUnreal.sh -RenderOffScreen -nosound -quality-level=Epic > /tmp/carla_server.log 2>&1 &"
for i in $(seq 180); do (echo > /dev/tcp/127.0.0.1/2002) 2>/dev/null && break; sleep 1; done
sleep 20  # the port opens before the map has finished loading
echo "CARLA up after ~$((i + 20))s (log: /tmp/carla_server.log)"
