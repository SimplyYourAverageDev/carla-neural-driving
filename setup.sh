#!/bin/bash
# One-time setup of a fresh Vast.ai RTX 5090 box (Ubuntu 22.04 image, NVIDIA driver >= 580, root, ~60 GB disk).
# Installs CARLA 1.0 (UE5, ~14 GB download), LEAD + the TransFuser v6 checkpoint, and the Python env.
# Idempotent: rerun after a failure. Takes ~20-30 min, mostly the CARLA download.
set -euxo pipefail

apt-get update -q
apt-get install -y -q vulkan-tools libvulkan1 xdg-user-dirs libsdl2-2.0-0 ffmpeg gcc git curl aria2 pigz libturbojpeg
# gcc: torch.compile's Triton backend needs a C compiler. /usr/bin/ffmpeg must have h264_nvenc (Ubuntu's does).

# --- CARLA 1.0 packaged server
mkdir -p /root/carla /root/vk /root/out
cd /root/carla
if [ ! -d Carla-1.0-Linux-Shipping ]; then
  aria2c -x 16 -s 16 -k 16M --continue=true --max-tries=10 --retry-wait=2 \
    -o CARLA_1.0.tar.gz https://downloads.carlasim.com/Linux/CARLA_1.0.tar.gz
  tar -I pigz -xf CARLA_1.0.tar.gz && rm CARLA_1.0.tar.gz
fi
id carla >/dev/null 2>&1 || useradd -m -s /bin/bash carla
usermod -aG video carla
chown -R carla:carla /root/carla/Carla-1.0-Linux-Shipping
chmod o+x /root /root/carla
# Containers have no X server; Vulkan works through NVIDIA's EGL-backed ICD.
echo '{"file_format_version":"1.0.1","ICD":{"library_path":"libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /root/vk/nvidia_egl.json
chmod o+r /root/vk/nvidia_egl.json

# --- LEAD (TransFuser v6), pinned to the release this code was written against
cd /root
[ -d lead ] || git clone -q https://github.com/kesai-labs/lead.git
git -C lead checkout -q 3764f79698922896638638df8062f2e064034610   # Release v1.5.1
pip install -q uv
[ -d /root/lead_env ] || uv venv -p 3.10 /root/lead_env
source /root/lead_env/bin/activate
uv pip install torch==2.8.0 torchvision==0.23.0   # PyPI torch 2.8.0 ships cu128 (Blackwell sm_120)
uv pip install timm==1.0.25 torchmetrics==1.9 lightning==2.6.1 numba==0.61.2 numpy==1.26 \
  opencv-python==4.11.0.86 imagecodecs==2025.3.30 pyturbojpeg==2.5 filterpy==1.4.5 shapely==2.0.4 \
  scipy==1.14.1 omegaconf==2.3 jaxtyping==0.3.2 beartype==0.21 pyyaml matplotlib==3.10.3 \
  "huggingface-hub[hf_xet]==0.36.2" pillow==10.2 tqdm psutil six setuptools==81 networkx==3.4.2 \
  tabulate transforms3d==0.4.1 py-trees==0.8.3 dictor==0.1.12 ephem==4.1.5 lmdb pynvvideocodec \
  "py123d @ git+https://github.com/kesai-labs/py123d@4d20a6cfd50f7966647448084f6482c0b65effff"
uv pip install --no-deps -e /root/lead
uv pip install /root/carla/Carla-1.0-Linux-Shipping/PythonAPI/carla/dist/carla-1.0-cp310-cp310-linux_x86_64.whl

# --- pretrained checkpoint (seed0 is the one used; ~260 MB)
[ -f /root/lead_ckpt/resnet34_v1.5.0/seed0/model_0030.pth ] || \
  hf download ln2697/transfuser-carla-123d --include "resnet34_v1.5.0/seed0/*" --local-dir /root/lead_ckpt

python -c "import torch, carla, lead, py123d, triton, PyNvVideoCodec; print('OK', torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
