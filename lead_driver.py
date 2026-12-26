"""LEAD TransFuser v6 (pretrained, CVPR 2026) driving a CARLA 1.0 (UE5) ego vehicle.

The network sees only what the CARLA leaderboard SENSORS track allows: three RGB
cameras, two LiDARs, four radars, GNSS, IMU, a speedometer and a sparse GPS route
(one point every ~200 m plus turns), the same interface it was trained on in
CARLA 0.9.15/0.9.16. It never sees the simulator's actor list, traffic-light
states or the dense lane-level plan; its control comes from its own predicted
path and target speed, tracked by LEAD's PID controllers.

Two shims make LEAD run against the CARLA 1.0 server:
  * LEAD validates the server version to pick its GNSS inverse projection; CARLA
    1.0 uses an ellipsoidal transverse Mercator neither of LEAD's formulas
    matches, so GNSS readings are inverted with the map's own geo-projection.
  * The leaderboard's sensor plumbing (spec -> blueprint attributes, callback
    parsing, speedometer pseudo-sensor) is reproduced here.
"""

import copy
import math
import queue
import time

import carla
import numpy as np

import torch
from leaderboard.utils.route_manipulation import _get_latlon_ref, _location_to_gps
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from lead.common.localization import gps as lead_gps
from lead.evaluation.agents.transfuser.transfuser_agent import TransfuserAgent


def install_offline_timm():
    """Skip timm's pretrained ImageNet download since PolicyRunner immediately loads the checkpoint with strict=True."""
    import timm

    if getattr(timm.create_model, "_offline_patched", False):
        return
    orig = timm.create_model

    def create_model_offline(*args, **kwargs):
        kwargs["pretrained"] = False
        return orig(*args, **kwargs)

    create_model_offline._offline_patched = True
    timm.create_model = create_model_offline


def install_gnss_inverse(world_map):
    """Replace LEAD's GNSS -> CARLA conversion by an exact inverse of CARLA 1.0's projection."""

    def to_geo(x, y):
        g = world_map.transform_to_geolocation(carla.Location(x=x, y=y, z=0.0))
        return g.latitude, g.longitude

    lat0, lon0 = to_geo(0.0, 0.0)
    lat1, _ = to_geo(0.0, 100.0)
    _, lon1 = to_geo(100.0, 0.0)
    k_lat, k_lon = (lat1 - lat0) / 100.0, (lon1 - lon0) / 100.0

    def convert(gnss, lat_ref, lon_ref, uses_transverse_mercator=True):
        lat, lon, alt = gnss
        x, y = (lon - lon0) / k_lon, (lat - lat0) / k_lat
        for _ in range(3):  # Newton steps with the (near-constant) Jacobian
            la, lo = to_geo(x, y)
            x += (lon - lo) / k_lon
            y += (lat - la) / k_lat
        return np.array([x, y, alt])

    lead_gps.convert_gnss_to_carla = convert
    lead_gps.gnss_uses_transverse_mercator = lambda client: True


def install_fast_lidar_raster():
    """Swap LEAD's np.histogramdd LiDAR splat for an equivalent np.bincount (same bins, ~4x faster).

    histogramdd bins are half-open [e_i, e_i+1) except the last, which is closed;
    clamping the index of x == max into the last cell reproduces that exactly.
    """
    from lead.common.sensors import ransac
    from lead.policy.transfuser.dataloader import features

    def rasterize_lidar_bev(lead_config, lidar_points_ego_frame, remove_ground_plane=False):
        cfg = lead_config.policy.transfuser
        ppm = int(cfg.bev_pixels_per_meter)
        x0, x1, y0, y1 = cfg.bev_min_x_meter, cfg.bev_max_x_meter, cfg.bev_min_y_meter, cfg.bev_max_y_meter
        nx, ny = (x1 - x0) * ppm, (y1 - y0) * ppm
        pts = lidar_points_ego_frame
        z = pts[..., 2]
        pts = pts[(z <= cfg.lidar_max_height_meter) & (cfg.lidar_min_height_meter <= z)]
        if remove_ground_plane:
            pts = pts[~ransac.remove_ground(pts, lead_config.expert)]
        x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
        ok = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        ix = np.minimum(((x[ok] - x0) * ppm).astype(np.int64), nx - 1)
        iy = np.minimum(((y[ok] - y0) * ppm).astype(np.int64), ny - 1)
        cells = np.bincount(ix * ny + iy, minlength=nx * ny).reshape(nx, ny).astype(np.float64)
        cap = cfg.max_lidar_points_per_bev_pixel
        np.minimum(cells, cap, out=cells)
        return (cells / cap).T.astype(np.float32)

    features.rasterize_lidar_bev = rasterize_lidar_bev


def install_sweep_filter_cache(size=16):
    """Memoize LEAD's per-sweep LiDAR filtering (radar merge + RANSAC ground removal).

    Each sweep stays in the 5-tick history and was re-filtered on every step; the
    filter is a deterministic function of the sweep alone (it runs before ego-motion
    alignment), so results are keyed on the sweep's contents.
    """
    from lead.policy.transfuser.dataloader import point_cloud

    original, cache = point_cloud._filter_sweep_points, {}

    def cached(lidar, radar, lead_config):
        key = (lidar.shape, hash(lidar.tobytes()), radar.shape, hash(radar.tobytes()))
        out = cache.get(key)
        if out is None:
            out = original(lidar, radar, lead_config)
            for a in out:
                a.setflags(write=False)  # shared across steps; consumers only read
            cache[key] = out
            if len(cache) > size:
                cache.pop(next(iter(cache)))
        return out

    point_cloud._filter_sweep_points = cached


def install_gpu_side_cast():
    """Upload TransFuser features in their native dtype and cast to float32 on the GPU.

    LEAD's features_to_batch casts on the CPU first, so the uint8 camera strip goes over
    as a 4x larger float32 array. uint8->float32 is exact and float64->float32 rounds the
    same on both devices, so the batch is unchanged. Also passes through pre-built GPU tensors.
    """
    from lead.policy.transfuser.transfuser import Transfuser

    def features_to_batch(self, features, device):
        batch = {"town": [features["town"]]}
        for key in ("rgb", "rasterized_lidar", "radar", "previous_target_point", "target_point",
                    "next_target_point", "speed"):
            if key in features:
                val = features[key]
                if isinstance(val, torch.Tensor):
                    t = val.to(device=device, dtype=torch.float32, non_blocking=True)
                    batch[key] = t if (key == "rasterized_lidar" and t.ndim == 4) else t[None]
                else:
                    batch[key] = torch.as_tensor(np.asarray(val), device=device).to(torch.float32)[None]
        return batch

    Transfuser.features_to_batch = features_to_batch


def install_gpu_lidar_pipeline(device="cuda", use_gpu_ransac=True):
    """Replace LEAD's CPU LiDAR 123D round-trip, tobytes() cache, RANSAC, align_lidar, and bincount
    with an O(1) object-id GPU sweep cache + custom Triton GPU ground removal + fused Triton
    multi-sweep alignment & BEV rasterization directly on GPU.
    """
    from collections import OrderedDict
    from lead.api.point_cloud_transforms import lidar_sweep_to_carla_ego_frame, radar_returns_to_carla_ego_frame
    from lead.common.sensors import point_clouds, ransac
    from lead.policy.transfuser.dataloader import features, point_cloud
    from cuda_kernels import GPULidarRasterizer
    from gpu_ransac import GPUGroundRemover

    cache: OrderedDict = OrderedDict()
    state = {"rasterizer": None, "ground_remover": None}

    def _get_gpu_ops(lead_config):
        if state["rasterizer"] is None:
            tcfg = lead_config.policy.transfuser
            state["rasterizer"] = GPULidarRasterizer(
                tcfg.bev_min_x_meter, tcfg.bev_max_x_meter,
                tcfg.bev_min_y_meter, tcfg.bev_max_y_meter,
                tcfg.lidar_min_height_meter, tcfg.lidar_max_height_meter,
                int(tcfg.bev_pixels_per_meter), int(tcfg.max_lidar_points_per_bev_pixel),
                device=device,
            )
            if use_gpu_ransac:
                dcfg = lead_config.expert.data_collection
                state["ground_remover"] = GPUGroundRemover(
                    dcfg.min_x_meter, dcfg.max_x_meter,
                    dcfg.min_y_meter, dcfg.max_y_meter,
                    device=device,
                )
        return state["rasterizer"], state["ground_remover"]

    def _filter_sweep_gpu(lidar_obj, radar_obj, lead_config, ground_remover):
        key = (id(lidar_obj), id(radar_obj) if radar_obj is not None else 0)
        hit = cache.get(key)
        if hit is not None:
            return hit

        tcfg = lead_config.policy.transfuser
        merge_radar = lead_config.expert.sensor_rig.use_radars and tcfg.merge_radar_into_lidar
        lidar_np = lidar_sweep_to_carla_ego_frame(lidar_obj)
        radar_np = (
            radar_returns_to_carla_ego_frame(radar_obj)[:, :3].astype(np.float64)
            if radar_obj is not None else np.zeros((0, 3), dtype=np.float64)
        )
        num_lidar = lidar_np.shape[0]
        num_radar = radar_np.shape[0]

        if merge_radar:
            dup_radar = point_cloud._duplicate_near_ego_radar_points(radar_np, lead_config)
            merged_np = np.concatenate([lidar_np, dup_radar], axis=0)
        else:
            merged_np = lidar_np

        if tcfg.remove_lidar_ground_points:
            if ground_remover is not None:
                merged_gpu = torch.from_numpy(np.ascontiguousarray(merged_np, dtype=np.float32)).to(device, non_blocking=True)
                gmask_gpu = ground_remover.remove_ground_gpu(merged_gpu)
                lidar_filt_gpu = merged_gpu[~gmask_gpu]
                if merge_radar and num_radar > 0:
                    rmask = gmask_gpu[num_lidar:num_lidar + num_radar].cpu().numpy()
                    radar_filt_np = radar_np[~rmask]
                else:
                    radar_filt_np = radar_np
            else:
                gmask = ransac.remove_ground(merged_np, lead_config.expert)
                lidar_filt_gpu = torch.from_numpy(np.ascontiguousarray(merged_np[~gmask], dtype=np.float32)).to(device, non_blocking=True)
                radar_filt_np = radar_np[~gmask[num_lidar:num_lidar + num_radar]] if (merge_radar and num_radar > 0) else radar_np
        else:
            lidar_filt_gpu = torch.from_numpy(np.ascontiguousarray(merged_np, dtype=np.float32)).to(device, non_blocking=True)
            radar_filt_np = radar_np

        out = (lidar_filt_gpu, radar_filt_np)
        cache[key] = out
        if len(cache) > 16:
            cache.popitem(last=False)
        return out

    def build_lidar_raster_gpu(scene_data, lead_config):
        if scene_data.lidar_sweeps is None:
            return {}
        if scene_data.rig_perturbation is not None:
            # Fallback for perturbed offline evaluation
            return _orig_build_lidar_raster(scene_data, lead_config)

        rasterizer, ground_remover = _get_gpu_ops(lead_config)
        tcfg = lead_config.policy.transfuser
        past_pos = np.asarray(scene_data.past_ego_positions, dtype=np.float64)
        past_yaw = np.asarray(scene_data.past_ego_yaws, dtype=np.float64)
        n_hist = min(len(past_pos), len(past_yaw))
        radar_sweeps = scene_data.radar_sweeps or {}

        sweeps_gpu, dxs, dys, dyaws = [], [], [], []
        radar_aligned_chunks = []
        for age in range(n_hist):
            if age > 0 and not tcfg.accumulate_lidar_sweeps:
                break
            l_obj = scene_data.lidar_sweeps.get(age)
            if l_obj is None:
                continue
            r_obj = radar_sweeps.get(age)
            l_gpu, r_np = _filter_sweep_gpu(l_obj, r_obj, lead_config, ground_remover)
            dx, dy = float(past_pos[age, 0]), float(past_pos[age, 1])
            dyaw = float(past_yaw[age])
            sweeps_gpu.append(l_gpu)
            dxs.append(dx)
            dys.append(dy)
            dyaws.append(dyaw)
            if tcfg.merge_radar_into_lidar and len(r_np) > 0:
                ra = point_clouds.align_lidar(r_np, np.array([-dx, -dy, 0.0]), -dyaw)
                ra = point_cloud._duplicate_near_ego_radar_points(ra, lead_config)
                if len(ra) > 0:
                    radar_aligned_chunks.append(ra)

        if radar_aligned_chunks:
            r_all = np.concatenate(radar_aligned_chunks, axis=0).astype(np.float32, copy=False)
            sweeps_gpu.append(torch.from_numpy(np.ascontiguousarray(r_all)).to(device, non_blocking=True))
            dxs.append(0.0)
            dys.append(0.0)
            dyaws.append(0.0)

        bev_gpu = rasterizer.rasterize_sweeps(sweeps_gpu, dxs, dys, dyaws)
        return {"rasterized_lidar": bev_gpu}

    _orig_build_lidar_raster = features.build_lidar_raster
    features.build_lidar_raster = build_lidar_raster_gpu


def install_fast_tracker_skip():
    """Skip unused WaypointTracker when route + target_speed modalities are active (saves GPU syncs)."""
    from lead.policy.transfuser.transfuser import AgentPrediction

    orig_build = TransfuserAgent._build_agent_prediction

    def fast_build(self, prediction, features):
        inf = self.lead_config.evaluation.inference
        if (
            inf.steer_modality == "route"
            and inf.throttle_modality == "target_speed"
            and inf.brake_modality == "target_speed"
            and prediction.route is not None
        ):
            ego_speed = features["speed"].unsqueeze(1)
            target_speed = self._post_process_target_speed(prediction)
            if target_speed is not None:
                steer, throttle, brake = self.path_speed_tracker.step(
                    prediction.route, target_speed, ego_speed
                )
                if brake > 0.0:
                    throttle = 0.0
                    if float(ego_speed.item()) < 0.01:
                        steer = 0.0
                return AgentPrediction(
                    prediction=prediction,
                    target_speed=target_speed,
                    steer=steer,
                    throttle=throttle,
                    brake=brake,
                    waypoints_steer=None,
                    waypoints_throttle=None,
                    waypoints_brake=None,
                    route_steer=steer,
                    target_speed_throttle=throttle,
                    target_speed_brake=brake,
                )
        return orig_build(self, prediction, features)

    TransfuserAgent._build_agent_prediction = fast_build


def install_parallel_camera_jpeg():
    """Run LEAD's per-camera BGR->RGB + JPEG round trip on a thread per camera (cv2 drops the GIL).

    Same operations and output as AbstractDrivingAgent._cameras, just not serialized.
    """
    import concurrent.futures

    import cv2
    from lead.api import abstract_driving_agent as ada

    pool = concurrent.futures.ThreadPoolExecutor(4)

    def jpeg(image, quality):
        _, encoded = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_BGR2RGB), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)

    def _cameras(self, sensor_data):
        quality = self.lead_config.evaluation.inference.jpeg_quality
        timestamp = self._timestamp()
        ids = list(self.policy.input_cameras)
        images = pool.map(lambda cid: jpeg(sensor_data[f"rgb_{ada.LEAD_INDEX_BY_CAMERA_ID[cid]}"], quality), ids)
        return [ada.Camera(metadata=self._camera_metadatas[cid], image=img,
                           camera_to_global_se3=self._camera_metadatas[cid].camera_to_imu_se3, timestamp=timestamp)
                for cid, img in zip(ids, images)]

    ada.AbstractDrivingAgent._cameras = _cameras


class _CachedMapWorld:
    """carla.World whose get_map() is fetched once.

    LEAD reads the map name every step via world.get_map(), which re-downloads
    the whole OpenDRIVE file over RPC.
    """

    def __init__(self, world):
        self._world = world
        self._map = world.get_map()

    def get_map(self):
        return self._map

    def __getattr__(self, name):
        return getattr(self._world, name)


class _Agent(TransfuserAgent):
    """TransfuserAgent without the leaderboard's infraction and video bookkeeping."""

    def _init(self):
        self._vehicle = CarlaDataProvider.get_hero_actor()
        self._world = _CachedMapWorld(self._vehicle.get_world())
        self.initialized = True

    def check_infractions(self):
        pass

    def save_step_visualizations(self, sensor_data):
        pass


# Blueprint attributes the leaderboard's AgentWrapper sets for each sensor type.
_LEADERBOARD_ATTRS = {
    "sensor.lidar.ray_cast": {
        "range": 85, "rotation_frequency": 10, "channels": 64, "upper_fov": 10, "lower_fov": -30,
        "points_per_second": 600000, "atmosphere_attenuation_rate": 0.004,
        "dropoff_general_rate": 0.45, "dropoff_intensity_limit": 0.8, "dropoff_zero_intensity": 0.4,
    },
    "sensor.other.radar": {"points_per_second": 1500, "range": 100},
    "sensor.other.gnss": {
        "noise_alt_stddev": 0.000005, "noise_lat_stddev": 0.000005, "noise_lon_stddev": 0.000005,
        "noise_alt_bias": 0.0, "noise_lat_bias": 0.0, "noise_lon_bias": 0.0,
    },
    "sensor.other.imu": {
        "noise_accel_stddev_x": 0.001, "noise_accel_stddev_y": 0.001, "noise_accel_stddev_z": 0.015,
        "noise_gyro_stddev_x": 0.001, "noise_gyro_stddev_y": 0.001, "noise_gyro_stddev_z": 0.001,
    },
}


def _parse(type_, data):
    """Sensor payload in the leaderboard SensorInterface's format."""
    if type_.startswith("sensor.camera"):
        return np.frombuffer(data.raw_data, np.uint8).reshape(data.height, data.width, 4).copy()
    if type_ == "sensor.lidar.ray_cast":
        return np.frombuffer(data.raw_data, np.float32).reshape(-1, 4).copy()
    if type_ == "sensor.other.radar":  # [depth, azimuth, altitude, velocity] flipped, as upstream
        return np.flip(np.frombuffer(data.raw_data, np.float32).reshape(-1, 4), 1).copy()
    if type_ == "sensor.other.gnss":
        return np.array([data.latitude, data.longitude, data.altitude], dtype=np.float64)
    if type_ == "sensor.other.imu":
        a, g = data.accelerometer, data.gyroscope
        return np.array([a.x, a.y, a.z, g.x, g.y, g.z, data.compass], dtype=np.float64)
    raise ValueError(type_)


def forward_speed(vehicle):
    """Speedometer pseudo-sensor of the leaderboard: velocity projected on the heading.

    ``vehicle``: a carla.Actor (latest state) or a carla.ActorSnapshot (a given frame).
    """
    v, rot = vehicle.get_velocity(), vehicle.get_transform().rotation
    p, y = math.radians(rot.pitch), math.radians(rot.yaw)
    return float(np.dot([v.x, v.y, v.z], [math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)]))


class NeuralDriver:
    """Owns the TransFuser agent and its sensor rig on one ego vehicle.

    Call order per simulation step: ``frame = world.tick()``, then
    ``control = driver.step(frame)``, then ``ego.apply_control(control)``.
    """

    def __init__(self, client, world, ego, route, checkpoint_dir, camera_attrs=None, compile_mode=None,
                 fast_mode=False, use_gpu_ransac=True, two_cam_reproj=False):
        """``route``: dense [(carla.Waypoint, RoadOption)] from GlobalRoutePlanner.trace_route.

        ``camera_attrs``: extra blueprint attributes for the RGB cameras, e.g. a
        CARLA 1.0 ``post_process_profile`` (the server default is AutomotiveHDR).
        ``compile_mode``: torch.compile mode for the network forward, e.g. "reduce-overhead"
        (inductor kernels + CUDA graphs, ~7x faster on a 5090; first steps compile for ~40 s).
        ``fast_mode``: enable custom Triton GPU LiDAR pipeline, async callback parsing, and
        fast tracker skip.
        ``two_cam_reproj``: render 2 wide-FOV CARLA cameras instead of 3 and synthesize LEAD's
        3 exact 384x384 rectilinear views via a custom Triton GPU homography kernel.
        """
        CarlaDataProvider.set_client(client)
        CarlaDataProvider.set_world(world)
        CarlaDataProvider.register_actor(ego)
        CarlaDataProvider._carla_actor_pool[ego.id] = ego  # what get_hero_actor() searches
        install_offline_timm()
        install_gnss_inverse(world.get_map())
        if fast_mode:
            install_gpu_lidar_pipeline(device="cuda", use_gpu_ransac=use_gpu_ransac)
            install_fast_tracker_skip()
        else:
            install_fast_lidar_raster()
            install_sweep_filter_cache()
        install_parallel_camera_jpeg()
        install_gpu_side_cast()
        self.fast_mode = fast_mode
        self.two_cam_reproj = two_cam_reproj
        self._reprojector = None
        self._rgb_ids = []
        self._cn_buf = None
        self.world, self.ego = world, ego
        self.sensor_wait = 0.0  # seconds spent blocked on sensor data, for callers' profiling

        # The leaderboard hands the agent the GPS route made with the map's
        # lat/lon reference and the Mercator formula; the agent downsamples it.
        lat_ref, lon_ref = _get_latlon_ref(world)
        dense = [(wp.transform, opt) for wp, opt in route]
        gps_route = [(_location_to_gps(lat_ref, lon_ref, tf.location), opt) for tf, opt in dense]
        self.agent = _Agent("127.0.0.1", 2000)
        self.agent.set_global_plan(gps_route, dense)
        self.agent.setup(checkpoint_dir)
        if compile_mode:
            torch.backends.cudnn.benchmark = True
            runner, eager_forward = self.agent.policy_runner, self.agent.policy_runner.forward

            def first_forward(data):
                # LEAD fills a few constant caches (positional embeddings) on first use; doing
                # that eagerly keeps them out of the CUDA-graph pool, where the next replay
                # would overwrite them. Only the runner's copy is compiled; the agent keeps
                # the eager module for featurization.
                out = eager_forward(data)
                runner.policy = torch.compile(runner.policy, mode=compile_mode)
                del runner.forward  # back to the class method, now on the compiled policy
                return out

            runner.forward = first_forward
        self.dt = world.get_settings().fixed_delta_seconds

        bp_lib = world.get_blueprint_library()
        self.sensors, self.queues = [], {}
        sensor_specs = self.agent.sensors()
        if two_cam_reproj:
            from camera_reproj import WIDE_CAM_SPECS, TwoCamToThreeReprojector
            rgb_specs = sorted((s for s in sensor_specs if s["type"] == "sensor.camera.rgb"), key=lambda s: s["id"])
            self._rgb_ids = [s["id"] for s in rgb_specs]
            self._reprojector = TwoCamToThreeReprojector(
                target_yaws=[s["yaw"] for s in rgb_specs],
                target_fov=float(rgb_specs[0]["fov"]),
            )
            non_rgb = [s for s in sensor_specs if s["type"] != "sensor.camera.rgb"]
            wide_specs = [dict(ws, type="sensor.camera.rgb") for ws in WIDE_CAM_SPECS]
            spawn_specs = non_rgb + wide_specs
        else:
            spawn_specs = sensor_specs

        for spec in spawn_specs:
            type_ = spec["type"]
            if type_ == "sensor.speedometer":
                continue
            bp = bp_lib.find(type_)
            attrs = dict(_LEADERBOARD_ATTRS.get(type_, {}))
            if type_ == "sensor.camera.rgb":
                attrs.update(image_size_x=spec["width"], image_size_y=spec["height"], fov=spec["fov"])
                attrs.update(camera_attrs or {})
            elif type_ == "sensor.other.radar":
                attrs.update(horizontal_fov=spec["horizontal_fov"], vertical_fov=spec["vertical_fov"])
            for k, v in attrs.items():
                bp.set_attribute(k, str(v))
            loc = carla.Location(x=spec["x"], y=spec["y"], z=spec["z"])
            rot = carla.Rotation() if type_ == "sensor.other.gnss" else \
                carla.Rotation(pitch=spec["pitch"], roll=spec["roll"], yaw=spec["yaw"])
            s = world.spawn_actor(bp, carla.Transform(loc, rot), attach_to=ego)
            q = queue.Queue()
            if fast_mode:
                def _cb(d, _t=type_, _q=q):
                    _q.put((d.frame, _parse(_t, d)))
                s.listen(_cb)
            else:
                s.listen(q.put)
            self.sensors.append(s)
            self.queues[spec["id"]] = (type_, q)
        self.step_count = 0
        self.raw = None  # last tick's parsed sensor data, for visualization

    def gather(self, frame, ego_state=None, timeout=60.0):
        t0, data = time.perf_counter(), {}
        if self.fast_mode:
            for sid, (_, q) in self.queues.items():
                while True:
                    f, arr = q.get(timeout=timeout)
                    if f == frame:
                        break
                data[sid] = (frame, arr)
        else:
            for sid, (type_, q) in self.queues.items():
                while True:
                    d = q.get(timeout=timeout)
                    if d.frame == frame:
                        break
                data[sid] = (frame, _parse(type_, d))
        if self.two_cam_reproj:
            wl = data.pop("wide_left")[1]
            wr = data.pop("wide_right")[1]
            c0, c1, c2 = self._reprojector.reproject_to_3_bgr(wl, wr)
            for sid, img in zip(self._rgb_ids, (c0, c1, c2)):
                data[sid] = (frame, img)
        data["speed"] = (frame, {"speed": np.float64(forward_speed(ego_state or self.ego))})
        self.sensor_wait += time.perf_counter() - t0
        return data

    def flush(self, frame):
        """Discard sensor data up to ``frame`` (warm-up ticks)."""
        self.gather(frame)

    def step(self, frame, ego_state=None):
        """``ego_state``: the ego's ActorSnapshot of ``frame``, needed when the next tick is
        already running (the live actor would report that newer frame's speed)."""
        data = self.gather(frame, ego_state)
        self.raw = {k: v[1] for k, v in data.items()}
        control = self.agent.run_step(data, self.step_count * self.dt)
        self.step_count += 1
        control.manual_gear_shift = False
        return control

    def prediction(self):
        """The network's outputs for the last step, as numpy (None before the first forward)."""
        ap = getattr(self.agent, "agent_prediction", None)
        if ap is None:
            return None
        p, f = ap.prediction, self.agent.features
        cfg = self.agent.lead_config.policy.transfuser

        def np_(t):
            return None if t is None else t[0].detach().float().cpu().numpy()

        boxes = None
        if p.bounding_box is not None:
            b = p.bounding_box.bounding_boxes_in_ego_frame
            boxes = b[0] if len(b) else np.zeros((0, 9))
        ts_dist = None if p.target_speed_distribution is None else \
            np.asarray(np.exp(np_(p.target_speed_distribution)) / np.exp(np_(p.target_speed_distribution)).sum())
        return {
            "route": np_(p.route),                       # (10, 2) ego frame, m
            "waypoints": np_(p.future_waypoints),         # (8, 2) at 4 Hz, ego frame
            "target_speed": float(ap.target_speed.reshape(-1)[0]) if ap.target_speed is not None else None,
            "target_speed_raw": float(p.target_speed_scalar.reshape(-1)[0]) if p.target_speed_scalar is not None else None,
            "speed_classes": list(cfg.target_speed_classes),
            "speed_probs": ts_dist,
            "boxes": boxes,                               # (K, 9) x,y,w,h,yaw,vel,brake,class,score
            "bev_semantic": None if p.bev_semantic is None else p.bev_semantic[0].argmax(0).cpu().numpy().astype(np.uint8),
            "semantic": None if p.semantic is None else p.semantic[0].argmax(0).cpu().numpy().astype(np.uint8),
            "depth": np_(p.depth),
            "target_points": {k: f[k][0].cpu().numpy() for k in ("previous_target_point", "target_point", "next_target_point") if k in f},
            "steer": float(ap.steer), "throttle": float(ap.throttle), "brake": float(ap.brake),
            "localized_xy": np.array(self.agent.localized_position, dtype=float),
            "compass": float(self.agent.compass),
            "radar_detections": np_(p.radar_predictions),  # (20, 4) x, y, v, valid
            # what the network was fed this step
            "rgb_input": f["rgb"][0].permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy(),  # (384, 1152, 3)
            "lidar_input": f["rasterized_lidar"][0, 0].float().cpu().numpy(),             # (320, 384)
            "radar_input": f["radar"][0].float().cpu().numpy() if "radar" in f else None,  # (300, 5)
            "speed_input": float(f["speed"][0]),
        }

    def prediction_gpu(self):
        """Fast GPU-resident prediction readout for GPUCompositor (zero image D2H, Triton CenterNet decode).

        Returns (gpu_tensors, cpu_meta) or None before the first forward.
        """
        ap = getattr(self.agent, "agent_prediction", None)
        if ap is None:
            return None
        from cuda_kernels import decode_centernet_ego_gpu

        p, f = ap.prediction, self.agent.features
        cfg = self.agent.lead_config.policy.transfuser

        def np_(t):
            return None if t is None else t[0].detach().float().cpu().numpy()

        if p.bounding_box is not None:
            self._cn_buf = decode_centernet_ego_gpu(p.bounding_box, self._cn_buf)
            b_all = self._cn_buf.cpu().numpy()
            boxes = b_all[b_all[:, 8] > cfg.box_confidence_threshold]
        else:
            boxes = np.zeros((0, 9), dtype=np.float32)

        ts_dist = None
        if p.target_speed_distribution is not None:
            ts_dist = torch.softmax(p.target_speed_distribution[0].detach().float(), dim=-1).cpu().numpy()

        gpu_tensors = {
            "rgb_chw": f["rgb"][0],
            "bev_logits": p.bev_semantic[0],
            "lidar_hw": f["rasterized_lidar"][0, 0],
            "sem_logits": p.semantic[0],
            "depth_hw": p.depth[0],
        }
        meta = {
            "route": np_(p.route),
            "waypoints": np_(p.future_waypoints),
            "target_speed": float(ap.target_speed.reshape(-1)[0]) if ap.target_speed is not None else None,
            "target_speed_raw": float(p.target_speed_scalar.reshape(-1)[0]) if p.target_speed_scalar is not None else None,
            "speed_classes": list(cfg.target_speed_classes),
            "speed_probs": ts_dist,
            "boxes": boxes,
            "target_points": {k: f[k][0].cpu().numpy() for k in ("previous_target_point", "target_point", "next_target_point") if k in f},
            "steer": float(ap.steer), "throttle": float(ap.throttle), "brake": float(ap.brake),
            "localized_xy": np.array(self.agent.localized_position, dtype=float),
            "compass": float(self.agent.compass),
            "radar_detections": np_(p.radar_predictions),
            "radar_input": f["radar"][0].float().cpu().numpy() if "radar" in f else None,
        }
        return gpu_tensors, meta

    def camera_specs(self):
        """(x, y, z, yaw_deg) of the input cameras in stitch order (left, front, right)."""
        cams = sorted((s for s in self.agent.sensors() if s["type"] == "sensor.camera.rgb"), key=lambda s: s["id"])
        return [(s["x"], s["y"], s["z"], s["yaw"], s["fov"]) for s in cams]

    def destroy(self):
        for s in self.sensors:
            s.stop()
            s.destroy()
        self.sensors = []
