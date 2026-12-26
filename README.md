# CARLA neural driving

This is a demo where a neural network drives a car around a city in CARLA, which is a free driving simulator. I used CARLA 1.0, the new version that runs on Unreal Engine 5, so it looks pretty realistic.

[![The network driving through the city](videos/preview.gif)](https://github.com/SimplyYourAverageDev/carla-neural-driving/releases/tag/v1.0)

That's a short bit of it. The full 74 second video is [on the release page](https://github.com/SimplyYourAverageDev/carla-neural-driving/releases/tag/v1.0), along with a second, shorter drive. There's also a smaller copy of the main video in this repo at [videos/demo.mp4](videos/demo.mp4).

## What you're looking at

Everything in the video is either something the network was given or something it predicted. The three pictures at the top are its cameras. The teal strip is the path it wants to take, the orange dots are where it thinks it will be over the next 2 seconds, and the blue boxes are cars it has spotted.

Along the bottom you can see its guess at a top-down map, the LiDAR and radar it gets, its guess at what each part of the image is and how far away it is, and then the speed, steering, throttle and brake. It also gets a few GPS points so it knows where to go. It doesn't get a map or any hidden info from the simulator.

In the main video it drives a 390 m route with 15 other cars and 30 people walking around. It got to the end without hitting anything. The parts where it sits and waits are sped up 3x.

## What I did and didn't make

I didn't train the network. It's called TransFuser v6 and it comes from the [LEAD project](https://github.com/kesai-labs/lead), who put their trained model online. It was trained on the older version of CARLA, so this repo is the code that gets it working in CARLA 1.0, plus the code that draws the video.

The rest of it is about speed. The first version, which made the main video, ran at about 11.6 frames per second. After that I moved a lot of the slow parts onto the GPU, like the LiDAR processing and drawing the video. I also tried using two wide cameras and warping them into the three views the network expects, because each extra camera slows CARLA down a lot. With all of that on, a short 250 frame test ran at about 23 frames per second. The same test without any of it ran at about 15.5.

## Running it

You need a Linux machine with a big NVIDIA GPU. I rented an RTX 5090 on Vast.ai with Ubuntu 22.04, and that's the only setup I've tried. The scripts expect to run as root with the repo in `/root/carla_demo`, and you need about 60 GB of disk space because CARLA is a 14 GB download.

```bash
git clone https://github.com/SimplyYourAverageDev/carla-neural-driving.git /root/carla_demo
cd /root/carla_demo
bash setup.sh          # about 20-30 minutes, mostly downloading CARLA
bash start_carla.sh    # starts the simulator
source env.sh
python -u demo.py --pipeline --out /root/out/demo.mp4
```

It sits there for about 30 seconds before the first frame while the model compiles. That's normal.

To run the faster version, add the extra flags:

```bash
python -u demo.py --pipeline --fast --gpu-render --no-rt --two-cam-reproj --out /root/out/demo.mp4
```

You can change `--seed` to get a different route, and `python demo.py --help` lists everything else. If CARLA dies right after starting, look in `/tmp/carla_server.log`.

## Where things are

`demo.py` is the main script. It adds the traffic, runs the drive and makes the video. `lead_driver.py` connects the network to CARLA. The GPU code is in `cuda_kernels.py`, `gpu_ransac.py`, `gpu_compositor.py`, `camera_reproj.py` and `nvenc_writer.py`. The files starting with `bench_` are the speed tests, and `nn_test.py` is a smaller test drive.

## Problems

The network sometimes decides it wants to stop for a split second while it's driving, then changes its mind. This happens on about 22% of the steps where the car is moving. You can see it as the blue line dropping to zero in the speed graph. The car mostly smooths it out, but I haven't fixed it.

It's also too careful at junctions without traffic lights. On one route it waited about 20 seconds before going.

## Credits

The model and driving agent are from [LEAD / TransFuser v6](https://github.com/kesai-labs/lead) ([paper](https://arxiv.org/abs/2512.20563)), and the simulator is [CARLA](https://github.com/carla-simulator/carla).
