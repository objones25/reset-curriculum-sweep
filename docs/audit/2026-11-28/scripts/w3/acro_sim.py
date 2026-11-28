"""CPU MuJoCo check (not mujoco_warp): does the acrobot / pendulum MJCF reach extreme speeds or go unstable under simple controls?"""
import subprocess, numpy as np, mujoco, warnings
def src(path):
    return subprocess.run(["git", "-C", "/Users/theelusivegerbilfish/Python_Projects/bucketing-sweep", "show", f"827bf3e:{path}"], capture_output=True, text=True, check=True).stdout
def mjcf_of(path):
    ns = {}
    code = src(path)
    # take only the constant block that defines _MJCF (no project imports needed)
    head = code.split('_FRAME_SKIP')[0]
    head = "\n".join(l for l in head.splitlines() if not l.startswith(("import torch", "from torch", "from resetsweep")))
    exec(head, ns)
    return ns["_MJCF"]
for name, path, nu in (("acrobot", "src/resetsweep/tasks/acrobot.py", 1), ("pendulum", "src/resetsweep/tasks/pendulum.py", 1)):
    m = mujoco.MjModel.from_xml_string(mjcf_of(path)); print(name, "integrator", m.opt.integrator, "dt", m.opt.timestep)
    for label, ctrl in (("constant +1", lambda d, t: 1.0), ("bang-bang along joint vel", lambda d, t: np.sign(d.qvel[-1]) or 1.0), ("random +-1 per control step", None)):
        d = mujoco.MjData(m); rng = np.random.default_rng(0); vmax = 0; bad = None; u = 1.0
        for t in range(200 * 5 * 5):  # 5 episodes' worth of substeps without reset
            if t % 5 == 0: u = rng.choice([-1.0, 1.0]) if ctrl is None else ctrl(d, t)
            d.ctrl[:] = u; mujoco.mj_step(m, d)
            vmax = max(vmax, float(np.abs(d.qvel).max()))
            if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number or not np.isfinite(d.qpos).all(): bad = t; break
        print(f"  {label:32s} max |qvel| = {vmax:9.1f} rad/s, unstable/NaN at substep: {bad}")
