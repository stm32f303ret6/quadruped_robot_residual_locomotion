#!/usr/bin/env python3
"""Watch, record or batch-evaluate a get-up policy on CPU MuJoCo.

    # statistics over many randomized episodes (parallel, headless)
    python3 play_getup_policy.py --model runs/<run>/final_model.zip \
        --normalize runs/<run>/vec_normalize.pkl --episodes 200

    # watch in the MuJoCo viewer, starting on the side
    python3 play_getup_policy.py --model ... --normalize ... --viewer --start side

    # one endless session: ENTER in the viewer window switches the servos off (the robot collapses) and on again
    python3 play_getup_policy.py --model ... --normalize ... --interactive

    # record a video (one episode per start pose)
    python3 play_getup_policy.py --model ... --normalize ... --video getup.mp4

    # get up with the policy, then lower the body to 85 mm with a scripted move (no retraining)
    python3 play_getup_policy.py --model ... --normalize ... --viewer --stand-height 0.085

    # zero-action baseline (servos just command the standing pose)
    python3 play_getup_policy.py --baseline --episodes 200

Start poses: stand, belly, side, back, random.

Policies trained with train_warp_ppo.py --stand-height get up straight into their low stance; the height is
read from the run's config.txt, no option needed.

The task version is picked from the policy's observation size (62: current,
46: the first policies, run with their legacy servo model).

Columns:
  success     standing tall and upright at the end of the episode
  clean       success with all four feet down and joints within 0.25 rad RMS of the stance
  cmd rate    mean |change of the servo targets| over the last second, rad/s (chatter shows up here)
  joint spd   mean |actuated joint speed| over the last second, rad/s (0 = holding still)
  height      mean body height at the end of the episode, mm

With --stand-height, success and clean are measured against the lowered stance once the robot is lowering.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

KINDS = ("stand", "belly", "side", "back", "random")


def policy_obs_dim(model: str) -> int:
    import json
    import zipfile

    with zipfile.ZipFile(model) as z:
        data = json.loads(z.read("data"))
    import base64
    import pickle

    space = pickle.loads(base64.b64decode(data["observation_space"][":serialized:"]))
    return int(space.shape[0])


def trained_target_height(model: str):
    """Low-stance body height the policy was trained for (from its run's config.txt), None: normal stance."""
    for d in Path(model).resolve().parents[:2]:  # run folder, or run folder above checkpoints/
        if (d / "config.txt").is_file():
            for line in (d / "config.txt").read_text().splitlines():
                if line.startswith("target_height:"):
                    v = line.split(":", 1)[1].strip()
                    return None if v == "None" else float(v)
            return None
    return None


def load_policy(model: str, normalize: str, env):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    policy = PPO.load(model, device="cpu")
    vn = None
    if normalize:
        vn = VecNormalize.load(normalize, DummyVecEnv([lambda: env]))
        vn.training = False
        vn.norm_reward = False
    return policy, vn


def make_env(args, seed: int):
    from envs.getup_common import GetupConfig, config_for_obs_dim
    from envs.getup_env import GetupEnv

    kw = dict(randomize=not args["no_randomize"], obs_noise=not args["no_noise"])
    if args.get("target_height"):
        kw["target_height"] = args["target_height"]
    if args.get("obs_dim"):
        cfg = config_for_obs_dim(args["obs_dim"], **kw)
    else:
        cfg = GetupConfig.legacy(**kw) if args.get("legacy") else GetupConfig(**kw)
    if args["no_noise"]:
        cfg.motor_noise_std = 0.0
    kp = args.get("servo_kp")
    if cfg.version >= 2:
        if kp is not None:
            cfg.servo_kp, cfg.kp_scale = kp, (1.0, 1.0)
        for name in ("armature", "damping", "frictionloss"):
            if args.get(name) is not None:
                setattr(cfg, f"servo_{name}", args[name])
                setattr(cfg, f"{name}_scale", (1.0, 1.0))
    else:
        if kp is not None:
            cfg.legacy_kp, cfg.kp_range = kp, (kp, kp)
        if args.get("kp_range") is not None:
            cfg.kp_range = tuple(args["kp_range"])
        if args.get("servo_tau") is not None:
            cfg.servo_tau = args["servo_tau"]
    if args.get("mass_range") is not None:
        cfg.mass_range = tuple(args["mass_range"])
    if args.get("push_vel"):
        cfg.push_vel = args["push_vel"]
    return GetupEnv(cfg, seed=seed)


class StandLower:
    """After the policy has stood up, ramp the servos to a symmetric lower stance and hold it.

    The policy gets control back if the robot tips over, and the lowering starts again once it stands.
    """

    HOLD_S, RAMP_S, FALL_UP = 0.3, 1.0, 0.8

    def __init__(self, env, height: float) -> None:
        from envs.getup_common import lowered_stance

        self.env, self.height = env, height
        self.normal_ref = (env.stand_height, env.stand_q)
        self.ctrl, self.q = lowered_stance(height, env.normal_height)
        self.pdt = env.dt * env.decimation
        self.active, self.t, self.start, self.handed_back = False, 0.0, None, False

    def reset(self) -> None:
        self.active, self.t = False, 0.0
        self.env.ctrl_override = None
        self.env.stand_height, self.env.stand_q = self.normal_ref

    def update(self) -> bool:
        """Call before every env step. True: the scripted stance is in control, not the policy."""
        env = self.env
        self.handed_back = False
        if self.active and env._frame()[3] < self.FALL_UP:
            self.reset()
            # hand back from the closest pose the policy's action mapping can express (feet below hips, short legs)
            env.pose = np.tile([0.0, -1.0, 0.0], 4)
            env.prev_action = np.zeros(12)
            env.prev_action2 = np.zeros(12)
            self.handed_back = True  # the observation must be rebuilt from this pose
        if not self.active:
            # wait for all four feet down: lowering with a leg still in the air jams that leg's linkage
            self.t = self.t + self.pdt if env.clean_stand() else 0.0
            if self.t < self.HOLD_S:
                return False
            self.active, self.t, self.start = True, 0.0, env.ctrl_des.copy()
            env.stand_height, env.stand_q = self.height, self.q
        self.t += self.pdt
        s = min(1.0, self.t / self.RAMP_S)
        env.ctrl_override = self.start + (self.ctrl - self.start) * s * s * (3.0 - 2.0 * s)
        return True


def run_episode(env, policy, vn, kind: str, seed: int, seconds: float, deterministic: bool, frame_cb=None,
                lower=None):
    if lower is not None:
        lower.reset()
    steps = int(seconds / (env.dt * env.decimation))
    obs, _ = env.reset(seed=seed, options={"start_kind": kind, "max_steps": steps})
    if frame_cb:
        frame_cb(env, kind, 0.0, False)
    standing = clean = False
    pdt = env.dt * env.decimation
    cmd_rate, joint_spd = [], []
    for t in range(steps):
        if (lower is not None and lower.update()) or policy is None:
            action = np.zeros(12, dtype=np.float32)
        else:
            if lower is not None and lower.handed_back:
                obs = env._obs()
            o = vn.normalize_obs(obs) if vn is not None else obs
            action, _ = policy.predict(o, deterministic=deterministic)
        prev = env.ctrl_des.copy()
        obs, _, term, trunc, info = env.step(action)
        cmd_rate.append(float(np.abs(env.ctrl_des - prev).mean()) / pdt)
        joint_spd.append(float(np.abs(env.data.sensordata[env.a_jvel]).mean()))
        standing, clean = info["standing"], info["clean"]
        if frame_cb:
            frame_cb(env, kind, (t + 1) * env.dt * env.decimation, standing)
        if term:
            break
    last_s = max(1, int(1.0 / pdt))
    return {"kind": kind, "seed": seed, "success": bool(standing), "clean": bool(clean),
            "ever_stood": env.first_stand is not None, "time_to_stand": env.first_stand,
            "final_height": env.height(),
            "cmd_rate": float(np.mean(cmd_rate[-last_s:])) if cmd_rate else 0.0,
            "joint_spd": float(np.mean(joint_spd[-last_s:])) if joint_spd else 0.0}


class StandSwitch:
    """Endless session with the stand switched on and off: on = the policy drives, off = servos unpowered."""

    KEYS = (257, 335)  # GLFW codes of ENTER and keypad ENTER; the viewer has no function of its own on them

    def __init__(self, env, policy, vn, deterministic: bool = True, lower=None) -> None:
        self.env, self.policy, self.vn, self.deterministic, self.lower = env, policy, vn, deterministic, lower
        self.presses = 0  # written by the viewer's thread, read by step()
        self.handled = 0
        self.on = True
        self.obs = None

    def key(self, code: int) -> None:
        if code in self.KEYS:
            self.presses += 1

    def reset(self, kind: str, seed: int) -> None:
        self.obs, _ = self.env.reset(seed=seed, options={"start_kind": kind, "max_steps": sys.maxsize})
        self.on, self.handled = True, self.presses
        if self.lower is not None:
            self.lower.reset()

    def toggle(self) -> None:
        self.on = not self.on
        if self.lower is not None:
            self.lower.reset()
        self.env.set_servo_power(self.on)
        if self.on:
            self.obs = self.env.sync_pose()  # the policy starts from wherever the legs ended up

    def step(self) -> bool:
        """One policy step. Returns False if the simulation blew up (call ``reset``)."""
        if self.presses != self.handled:
            odd = (self.presses - self.handled) % 2
            self.handled = self.presses
            if odd:
                self.toggle()
        action = np.zeros(12, dtype=np.float32)
        if self.on and not (self.lower is not None and self.lower.update()):
            if self.lower is not None and self.lower.handed_back:
                self.obs = self.env._obs()
            o = self.vn.normalize_obs(self.obs) if self.vn is not None else self.obs
            action, _ = self.policy.predict(o, deterministic=self.deterministic)
        self.obs, _, bad, _, _ = self.env.step(action)
        return not bad


def run_interactive(env, policy, vn, kind: str, seed: int, deterministic: bool, lower=None) -> None:
    import mujoco
    import mujoco.viewer

    from utils.viewer_utils import wait_for_viewer_at_exit

    switch = StandSwitch(env, policy, vn, deterministic, lower)
    # builds the pose lookup table now: on the first ENTER it would freeze the window in the middle of the stand-up
    env.sync_pose()
    switch.reset(kind, seed)
    pdt = env.dt * env.decimation
    print("ENTER in the viewer window: stand on/off. Close the window to quit.")
    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=switch.key) as viewer:
        wait_for_viewer_at_exit()
        viewer.cam.distance, viewer.cam.elevation = 0.6, -20.0
        shown, due = None, time.time()
        while viewer.is_running():
            if not switch.step():
                print("simulation became unstable, restarting")
                seed += 1
                switch.reset(kind, seed)
            if switch.on != shown:
                shown = switch.on
                print(f"stand {'ON' if shown else 'OFF'}")
                viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                                  "STAND ON" if shown else "STAND OFF", "ENTER: switch"))
            viewer.sync()
            due = max(due + pdt, time.time() - 0.1)  # real time; don't rush to catch up after a stall
            time.sleep(max(0.0, due - time.time()))


def _worker(job):
    import torch

    torch.set_num_threads(1)
    args, episodes = job
    env = make_env(args, seed=0)
    policy, vn = (None, None) if args["baseline"] else load_policy(args["model"], args["normalize"], env)
    lower = StandLower(env, args["stand_height"]) if args["stand_height"] else None
    return [run_episode(env, policy, vn, kind, seed, args["seconds"], not args["stochastic"], lower=lower)
            for kind, seed in episodes]


class VideoWriter:
    def __init__(self, path: str, env, width: int = 640, height: int = 480, fps: int = 50, title: str = "") -> None:
        import mujoco

        self.title = title
        self.mujoco = mujoco
        self.renderer = mujoco.Renderer(env.model, height, width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = env.robot_bid
        self.cam.distance, self.cam.elevation, self.cam.azimuth = 0.6, -20.0, 135.0
        self.every = max(1, int(round(1.0 / (fps * env.dt * env.decimation))))
        self.count = 0
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p",
             "-vcodec", "libx264", "-crf", "23", path],
            stdin=subprocess.PIPE,
        )

    def __call__(self, env, kind: str, t: float, standing: bool) -> None:
        import cv2

        self.count += 1
        if (self.count - 1) % self.every:
            return
        self.renderer.update_scene(env.data, camera=self.cam)
        frame = np.ascontiguousarray(self.renderer.render())
        label = f"start: {kind}   t={t:4.2f}s   {'STANDING' if standing else ''}"
        if self.title:
            cv2.putText(frame, self.title, (12, frame.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        self.proc.stdin.write(frame.tobytes())

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait()
        self.renderer.close()


def summarize(results, label: str) -> None:
    print(f"\n=== {label} ===")
    print(f"{'start':>7} {'n':>4} {'success':>8} {'clean':>6} {'ever stood':>11} {'time to stand':>14}"
          f" {'cmd rate':>9} {'joint spd':>10} {'height':>7}")
    for kind in KINDS + ("all",):
        rs = [r for r in results if kind == "all" or r["kind"] == kind]
        if not rs:
            continue
        tts = [r["time_to_stand"] for r in rs if r["time_to_stand"] is not None]
        tts_txt = f"{np.mean(tts):.2f} s" if tts else "-"
        print(f"{kind:>7} {len(rs):4d} {np.mean([r['success'] for r in rs]):8.2f} {np.mean([r['clean'] for r in rs]):6.2f}"
              f" {np.mean([r['ever_stood'] for r in rs]):11.2f} {tts_txt:>14}"
              f" {np.mean([r['cmd_rate'] for r in rs]):9.2f} {np.mean([r['joint_spd'] for r in rs]):10.2f}"
              f" {1000 * np.mean([r['final_height'] for r in rs]):7.1f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--normalize")
    ap.add_argument("--baseline", action="store_true", help="zero action: servos hold the standing pose")
    ap.add_argument("--start", default="all", help=f"one of {KINDS} or 'all'")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--no-randomize", action="store_true")
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--legacy", action="store_true", help="--baseline only: use the version-1 task")
    ap.add_argument("--servo-kp", type=float, default=None,
                    help="fix the servo position gain in N*m/rad (default: randomized like training)")
    ap.add_argument("--armature", type=float, default=None, help="fix the servo rotor inertia (kg*m^2)")
    ap.add_argument("--damping", type=float, default=None, help="fix the servo back-EMF damping (N*m*s/rad)")
    ap.add_argument("--frictionloss", type=float, default=None, help="fix the servo friction loss (N*m)")
    ap.add_argument("--kp-range", type=float, nargs=2, default=None,
                    help="legacy policies: servo stiffness range, log-uniform (default 10 40)")
    ap.add_argument("--servo-tau", type=float, default=None,
                    help="legacy policies: servo damping time constant kv/kp in s")
    ap.add_argument("--mass-range", type=float, nargs=2, default=None,
                    help="body mass multiplier range (training: 0.9 1.5)")
    ap.add_argument("--push-vel", type=float, default=0.0, help="random shoves up to this body speed (m/s)")
    ap.add_argument("--stand-height", type=float, default=None,
                    help="after getting up, lower the body to this height in m (about 0.069-0.109; "
                         "default: stay in the stance the policy was trained for)")
    ap.add_argument("--title", default="", help="caption at the bottom of the video")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--interactive", action="store_true",
                    help="viewer without episodes: ENTER switches the stand off (servos unpowered, legs move "
                         "freely) and on again; starts standing unless --start")
    ap.add_argument("--video", default=None, help="write an mp4 (one episode per start pose unless --start)")
    ap.add_argument("--video-episodes", type=int, default=2, help="episodes per start pose in the video")
    ap.add_argument("--workers", type=int, default=max(1, min(mp.cpu_count() - 2, 14)))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not a.baseline and not a.model:
        ap.error("--model required unless --baseline")
    if a.interactive and a.baseline:
        ap.error("--interactive needs a policy (--model) to stand up with")
    if a.interactive and a.video:
        ap.error("--interactive and --video cannot be combined")
    args = dict(model=a.model, normalize=a.normalize, baseline=a.baseline, seconds=a.seconds,
                stochastic=a.stochastic, no_randomize=a.no_randomize, no_noise=a.no_noise,
                servo_kp=a.servo_kp, servo_tau=a.servo_tau, mass_range=a.mass_range, kp_range=a.kp_range,
                armature=a.armature, damping=a.damping, frictionloss=a.frictionloss, legacy=a.legacy,
                push_vel=a.push_vel, stand_height=a.stand_height,
                target_height=None if a.baseline else trained_target_height(a.model),
                obs_dim=None if a.baseline else policy_obs_dim(a.model))
    kinds = KINDS if a.start == "all" else (a.start,)
    label = "baseline (hold stance)" if a.baseline else a.model

    if a.interactive:
        env = make_env(args, seed=a.seed)
        policy, vn = load_policy(a.model, a.normalize, env)
        run_interactive(env, policy, vn, "stand" if a.start == "all" else a.start, a.seed, not a.stochastic,
                        lower=StandLower(env, a.stand_height) if a.stand_height else None)
        return 0

    if a.viewer or a.video:
        env = make_env(args, seed=a.seed)
        policy, vn = (None, None) if a.baseline else load_policy(a.model, a.normalize, env)
        lower = StandLower(env, a.stand_height) if a.stand_height else None
        results = []
        if a.video:
            writer = VideoWriter(a.video, env, title=a.title)
            for i in range(a.video_episodes):
                for kind in kinds:
                    results.append(run_episode(env, policy, vn, kind, a.seed + 100 * i + KINDS.index(kind),
                                               a.seconds, not a.stochastic, frame_cb=writer, lower=lower))
            writer.close()
            print(f"video written to {a.video}")
        else:
            import mujoco.viewer

            from utils.viewer_utils import wait_for_viewer_at_exit

            with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
                wait_for_viewer_at_exit()
                viewer.cam.distance, viewer.cam.elevation = 0.6, -20.0
                pdt = env.dt * env.decimation

                def cb(env_, kind, t, standing):
                    t0 = time.time()
                    viewer.sync()
                    time.sleep(max(0.0, pdt - (time.time() - t0)))

                i = 0
                while viewer.is_running() and i < a.episodes:
                    kind = kinds[i % len(kinds)]
                    r = run_episode(env, policy, vn, kind, a.seed + i, a.seconds, not a.stochastic, frame_cb=cb,
                                    lower=lower)
                    print(f"episode {i}: start={kind} success={r['success']} time_to_stand={r['time_to_stand']}")
                    results.append(r)
                    i += 1
        summarize(results, label)
        return 0

    episodes = [(kinds[i % len(kinds)], a.seed + i) for i in range(a.episodes)]
    chunks = [episodes[i::a.workers] for i in range(a.workers)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        results = [r for part in pool.map(_worker, [(args, c) for c in chunks if c]) for r in part]
    summarize(results, label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
