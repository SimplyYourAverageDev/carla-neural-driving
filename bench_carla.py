#!/usr/bin/env python3
"""Times the CARLA 1.0 server with different sensors turned on (RTX 5090).

Measures server tick + sensor gather times for:
  - empty world
  - traffic (15 NPCs + 30 walkers)
  - 3x 384x384 RGB cameras: default (RT on), RT off, DLSS 50%, DLSS 67%, postprocess off
  - 2x 600k/s LiDARs
  - 4x Radars
  - full LEAD rig under each camera option
"""

import argparse
import queue
import random
import time
import carla
import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None
from PIL import Image


def lap_var(im):
    g = im.mean(axis=2, dtype=np.float64)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def save_bgr(path, bgr):
    if cv2 is not None:
        cv2.imwrite(path, bgr)
    else:
        Image.fromarray(bgr[:, :, ::-1]).save(path)


def run_ablation(world, client, bp_lib, ego, sensors_cfg, n_warmup=15, n_ticks=60):
    sensors, queues = [], []
    try:
        for bpid, attrs, tf in sensors_cfg:
            bp = bp_lib.find(bpid)
            for k, v in attrs.items():
                if bp.has_attribute(k):
                    bp.set_attribute(k, str(v))
            s = world.spawn_actor(bp, tf, attach_to=ego)
            q = queue.Queue()
            s.listen(q.put)
            sensors.append(s)
            queues.append(q)

        for _ in range(n_warmup):
            f = world.tick()
            for q in queues:
                while q.get(timeout=30).frame != f:
                    pass

        t_tick, t_gather = [], []
        last_imgs = []
        for i in range(n_ticks):
            t0 = time.perf_counter()
            f = world.tick()
            t1 = time.perf_counter()
            imgs = []
            for q in queues:
                while True:
                    d = q.get(timeout=30)
                    if d.frame == f:
                        if i == n_ticks - 1 and hasattr(d, "raw_data") and hasattr(d, "height"):
                            imgs.append(np.frombuffer(d.raw_data, np.uint8).reshape(d.height, d.width, 4)[:, :, :3].copy())
                        break
            t2 = time.perf_counter()
            t_tick.append((t1 - t0) * 1000)
            t_gather.append((t2 - t1) * 1000)
            if i == n_ticks - 1:
                last_imgs = imgs
        tot = [a + b for a, b in zip(t_tick, t_gather)]
        return float(np.median(t_tick)), float(np.median(t_gather)), float(np.median(tot)), last_imgs
    finally:
        for s in sensors:
            s.stop()
            s.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="Epic")
    ap.add_argument("--ticks", type=int, default=60)
    args = ap.parse_args()

    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(120.0)
    world = client.get_world()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)

    bp_lib = world.get_blueprint_library()
    sps = world.get_map().get_spawn_points()
    random.seed(11)
    actors = []
    try:
        ego = world.spawn_actor(bp_lib.find("vehicle.lincoln.mkz"), sps[0])
        actors.append(ego)
        ego.set_autopilot(True, tm.get_port())

        cam_tfs = [
            carla.Transform(carla.Location(0.5, -0.5, 1.5), carla.Rotation(yaw=-60)),
            carla.Transform(carla.Location(0.5, 0.0, 1.5), carla.Rotation(yaw=0)),
            carla.Transform(carla.Location(0.5, 0.5, 1.5), carla.Rotation(yaw=60)),
        ]
        lidar_attrs = {
            "range": 85, "rotation_frequency": 10, "channels": 64, "upper_fov": 10, "lower_fov": -30,
            "points_per_second": 600000, "atmosphere_attenuation_rate": 0.004,
            "dropoff_general_rate": 0.45, "dropoff_intensity_limit": 0.8, "dropoff_zero_intensity": 0.4,
        }
        lidars = [
            ("sensor.lidar.ray_cast", lidar_attrs, carla.Transform(carla.Location(0, 0, 2.5))),
            ("sensor.lidar.ray_cast", lidar_attrs, carla.Transform(carla.Location(0, 0, 2.5), carla.Rotation(yaw=180))),
        ]
        radars = [
            ("sensor.other.radar", {"points_per_second": 1500, "range": 100, "horizontal_fov": 30, "vertical_fov": 10},
             carla.Transform(carla.Location(2.0, 0, 0.5), carla.Rotation(yaw=y)))
            for y in (0, 90, 180, -90)
        ]

        def cams(extra):
            base = {"image_size_x": 384, "image_size_y": 384, "fov": 90}
            base.update(extra)
            return [("sensor.camera.rgb", base, tf) for tf in cam_tfs]

        print(f"=== CARLA Server Ablation [{args.tag}] ===")
        # 1. No traffic, no sensors
        tk, ga, tot, _ = run_ablation(world, client, bp_lib, ego, [], n_ticks=args.ticks)
        print(f"  0. empty world (1 ego)          : tick={tk:5.1f} ms  gather={ga:4.1f} ms  total={tot:5.1f} ms ({1000/tot:5.1f} Hz)")

        # Spawn 15 NPCs + 30 walkers
        car_bps = [x for x in bp_lib.filter("vehicle.*") if not x.has_attribute("number_of_wheels") or int(x.get_attribute("number_of_wheels")) == 4]
        batch = [carla.command.SpawnActor(random.choice(car_bps), sp).then(
            carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())) for sp in sps[1:16]]
        for r in client.apply_batch_sync(batch, True):
            if not r.error:
                actors.append(world.get_actor(r.actor_id))

        cases = [
            ("1. traffic only (0 sensors)", []),
            ("2. 2x LiDAR only", lidars),
            ("3. 4x Radar only", radars),
            ("4. 3x RGB default (RT=on)", cams({})),
            ("5. 3x RGB RT=off", cams({"use_ray_tracing": False})),
            ("6. 3x RGB DLSS 50% (RT=off)", cams({"use_ray_tracing": False, "enable_dlss": True, "dlss_screen_percentage": 50})),
            ("7. 3x RGB DLSS 50% (RT=on)", cams({"use_ray_tracing": True, "enable_dlss": True, "dlss_screen_percentage": 50})),
            ("8. 3x RGB postproc=off", cams({"use_ray_tracing": False, "enable_postprocess_effects": False})),
            ("9. FULL rig (RT=on)", cams({}) + lidars + radars),
            ("10. FULL rig (RT=off)", cams({"use_ray_tracing": False}) + lidars + radars),
            ("11. FULL rig (RT=off + DLSS50)", cams({"use_ray_tracing": False, "enable_dlss": True, "dlss_screen_percentage": 50}) + lidars + radars),
        ]
        for label, cfg in cases:
            tk, ga, tot, imgs = run_ablation(world, client, bp_lib, ego, cfg, n_ticks=args.ticks)
            lap = float(np.mean([lap_var(im) for im in imgs])) if imgs else 0.0
            print(f"  {label:32s}: tick={tk:5.1f} ms  gather={ga:4.1f} ms  total={tot:5.1f} ms ({1000/tot:5.1f} Hz)  sharp={lap:6.1f}", flush=True)
            if imgs and label.startswith(("4.", "5.", "6.", "7.", "8.")):
                safe = label.split()[0].replace(".", "")
                save_bgr(f"/root/out/ablate_{args.tag}_{safe}.png", np.concatenate(imgs, axis=1))
    finally:
        for a in actors:
            if a.is_alive:
                a.destroy()
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        tm.set_synchronous_mode(False)


if __name__ == "__main__":
    main()
