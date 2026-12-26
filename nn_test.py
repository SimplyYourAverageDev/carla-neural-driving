"""Zero-shot check of TransFuser v6 driving in CARLA 1.0: stats + a small debug video.

Ground truth (ego pose, collisions) is used here only to score the drive.
"""

import argparse
import collections
import math
import os
import random
import subprocess
import time

import carla
import cv2
import numpy as np
from agents.navigation.global_route_planner import GlobalRoutePlanner

from lead_driver import NeuralDriver

BEV_COLORS = np.array([[0, 0, 0], [250, 250, 250], [255, 255, 0], [160, 160, 0], [15, 60, 255], [0, 255, 0],
                       [255, 0, 0], [255, 0, 255], [255, 0, 0], [0, 255, 0], [255, 0, 0], [0, 0, 255]], np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/lead_ckpt/resnet34_v1.5.0/seed0")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--npcs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--min-route", type=float, default=300)
    ap.add_argument("--max-route", type=float, default=600)
    ap.add_argument("--out", default="/root/out/nn_test.mp4")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--camera-profile", default="")
    ap.add_argument("--compile", default="reduce-overhead")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    random.seed(args.seed)

    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(120.0)
    world = client.get_world()
    wmap = world.get_map()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)

    actors, driver, ff = [], None, None
    try:
        bp_lib = world.get_blueprint_library()
        sps = wmap.get_spawn_points()
        grp = GlobalRoutePlanner(wmap, 1.0)
        for _ in range(400):
            a, b = random.sample(sps, 2)
            route = grp.trace_route(a.location, b.location)
            length = sum(route[i][0].transform.location.distance(route[i + 1][0].transform.location)
                         for i in range(len(route) - 1))
            if args.min_route <= length <= args.max_route:
                break
        print(f"route {length:.0f} m, {len(route)} wps", flush=True)

        ego_bp = bp_lib.find("vehicle.lincoln.mkz")
        ego_bp.set_attribute("role_name", "hero")
        ego = world.spawn_actor(ego_bp, a)
        actors.append(ego)
        print("ego extent", ego.bounding_box.extent, flush=True)

        car_bps = [x for x in bp_lib.filter("vehicle.*") if int(x.get_attribute("number_of_wheels")) == 4]
        others = [sp for sp in sps if sp.location.distance(a.location) > 10]
        random.shuffle(others)
        batch = [carla.command.SpawnActor(random.choice(car_bps), sp).then(
            carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())) for sp in others[:args.npcs]]
        for r in client.apply_batch_sync(batch, True):
            if not r.error:
                actors.append(world.get_actor(r.actor_id))

        collisions = []
        col_bp = bp_lib.find("sensor.other.collision")
        col = world.spawn_actor(col_bp, carla.Transform(), attach_to=ego)
        col.listen(lambda e: collisions.append((e.frame, e.other_actor.type_id)))
        actors.append(col)

        for tl in world.get_actors().filter("traffic.traffic_light"):
            tl.set_red_time(4.0)
            tl.set_yellow_time(2.0)
            tl.set_green_time(6.0)

        t = time.time()
        driver = NeuralDriver(client, world, ego, route, args.ckpt,
                              camera_attrs={"post_process_profile": args.camera_profile} if args.camera_profile else None,
                              compile_mode=args.compile or None)
        print(f"agent setup {time.time() - t:.1f}s, {len(driver.sensors)} sensors", flush=True)
        for _ in range(10):  # leaderboard discards the first ticks
            driver.flush(world.tick())

        ff = subprocess.Popen(["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                               "-s", "1536x384", "-r", "20", "-i", "-", "-c:v", "h264_nvenc", "-cq", "23",
                               "-pix_fmt", "yuv420p", args.out], stdin=subprocess.PIPE)
        route_xy = np.array([[w.transform.location.x, w.transform.location.y] for w, _ in route])
        t_agent, loc_err, yaw_err = [], [], []
        moved, prog, lat_dev = 0.0, 0, []
        stops = collections.Counter()
        prev = ego.get_location()
        for step in range(args.steps):
            frame = world.tick()
            t0 = time.time()
            if args.profile and step == 50:
                import cProfile
                prof = cProfile.Profile()
                prof.enable()
            control = driver.step(frame)
            if args.profile and step == 110:
                prof.disable()
                import pstats
                pstats.Stats(prof).sort_stats("cumulative").print_stats(35)
                pstats.Stats(prof).sort_stats("tottime").print_stats(25)
            t_agent.append(time.time() - t0)
            ego.apply_control(control)

            tf = ego.get_transform()
            moved += tf.location.distance(prev)
            prev = tf.location
            p = driver.prediction()
            if p is not None:
                loc_err.append(float(np.hypot(*(p["localized_xy"] - [tf.location.x, tf.location.y]))))
                yaw_err.append(abs((math.degrees(p["compass"]) - tf.rotation.yaw + 180) % 360 - 180))
            # route progress (scoring only): nearest dense route point within a forward window
            d = np.hypot(*(route_xy[prog:prog + 60] - [tf.location.x, tf.location.y]).T)
            prog += int(np.argmin(d))
            remain = float(len(route_xy) - 1 - prog)  # ~1 m spacing
            lat_dev.append(float(d.min()))
            if driver.raw["speed"]["speed"] < 0.1:
                stops[ego.get_traffic_light_state().name if ego.is_at_traffic_light() else "no_light"] += 1
            if step % 40 == 0:
                ts = p["target_speed"] if p else None
                print(f"step {step} v={3.6 * driver.raw['speed']['speed']:.1f}km/h tgt={ts} "
                      f"steer={control.steer:+.2f} thr={control.throttle:.2f} brk={control.brake:.2f} "
                      f"moved={moved:.0f}m to_goal={remain:.0f}m agent={np.mean(t_agent[-40:]) * 1000:.0f}ms "
                      f"locerr={np.mean(loc_err[-40:]) if loc_err else 0:.2f}m yawerr={np.mean(yaw_err[-40:]) if yaw_err else 0:.1f}deg "
                      f"collisions={len(collisions)} dev={lat_dev[-1]:.2f}m", flush=True)

            # debug frame: the three input cameras + the predicted BEV with route/waypoints
            cams = [driver.raw[k][:, :, :3] for k in sorted(k for k in driver.raw if k.startswith("rgb"))]
            img = np.concatenate(cams, axis=1)
            bev = np.zeros((384, 384, 3), np.uint8)
            if p is not None and p["bev_semantic"] is not None:
                # raw grid: rows = ego y in [-40, 40], cols = ego x in [-32, 64]; rotate so forward is up
                sem = np.rot90(BEV_COLORS[p["bev_semantic"]][:, :, ::-1])
                bev = np.zeros((384, 384, 3), np.uint8)
                bev[:, 32:352] = cv2.resize(np.ascontiguousarray(sem), (320, 384), interpolation=cv2.INTER_NEAREST)
                sx = sy = 1.0

                def px(xy):  # ego (x fwd, y right) -> BEV image; x in [-32, 64], y in [-40, 40], 4 px/m
                    return int(32 + (xy[1] + 40) * 4 * sx), int((64 - xy[0]) * 4 * sy)
                for q in p["route"]:
                    cv2.circle(bev, px(q), 3, (255, 0, 0), -1)
                for q in p["waypoints"]:
                    cv2.circle(bev, px(q), 4, (0, 0, 255), -1)
                cv2.circle(bev, px(p["target_points"]["target_point"]), 6, (0, 255, 255), 2)
                for bx in p["boxes"]:
                    cv2.circle(bev, px(bx[:2]), 5, (255, 0, 255), 1)
                cv2.putText(img, f"v {3.6 * driver.raw['speed']['speed']:.0f} tgt {3.6 * (p['target_speed'] or 0):.0f} km/h "
                            f"s{control.steer:+.2f} t{control.throttle:.2f} b{control.brake:.2f}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            ff.stdin.write(np.ascontiguousarray(np.concatenate([img, bev], axis=1)).tobytes())
            if remain < 5:
                print("REACHED GOAL", flush=True)
                break
        print(f"done: moved {moved:.0f} m of {length:.0f}, collisions {collisions[:10]}, "
              f"mean agent {np.mean(t_agent) * 1000:.0f} ms, mean loc err {np.mean(loc_err):.2f} m, "
              f"route dev mean {np.mean(lat_dev):.2f} max {np.max(lat_dev):.2f} m, stopped ticks by GT light {dict(stops)}", flush=True)
    finally:
        if ff:
            ff.stdin.close()
            ff.wait()
        if driver:
            driver.destroy()
        for x in actors:
            if x.is_alive:
                x.destroy()
        s = world.get_settings()
        s.synchronous_mode = False
        s.fixed_delta_seconds = None
        world.apply_settings(s)
        tm.set_synchronous_mode(False)


if __name__ == "__main__":
    main()
