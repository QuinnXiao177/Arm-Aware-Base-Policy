"""Inference-only runner for the eight supplied evaluation commands."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOW_CHECKPOINT = 'weight/low/5d_0.10_0.20_44000/model_44000.pt'
CHECKPOINTS = {
    'teacher': 'weight/DQ_teacher/5d_0.10_0.20_44000/teacher.pt',
    'student': 'weight/DQ_stu/5d_0.10_0.20_44000/student.pt',
}


def get_args(role, argv=None):
    parser = argparse.ArgumentParser(description='Table 4 evaluation only', allow_abbrev=False)
    parser.add_argument('--task', required=True, choices=['B1Z1PickMulti'])
    parser.add_argument('--bench_task_level', required=True, choices=['Level01', 'Level02', 'Level03', 'Level04'])
    parser.add_argument('--checkpoint', required=True, choices=[CHECKPOINTS[role]])
    for flag in ('roboinfo', 'observe_gait_commands', 'small_value_set_zero', 'rand_control', 'headless'):
        parser.add_argument('--' + flag, action='store_true', required=True)
    for flag in ('rl_device', 'sim_device'):
        parser.add_argument('--' + flag, type=str, required=True)
    parser.add_argument('--low_policy_variant', required=True, choices=['3d_m_a2b'])
    parser.add_argument('--low_policy_path', required=True, choices=[LOW_CHECKPOINT])
    args = parser.parse_args(argv)
    return args


def grasp_tensors(num_envs):
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation

    with np.load(ROOT / 'data/grasps.npz') as data:
        cube_states = torch.from_numpy(data['cube_states'])
        grasps = torch.from_numpy(data['grasps'])
    cube_rpy = torch.tensor(Rotation.from_quat(cube_states[:, 3:7].numpy()).as_euler('xyz'))
    cube_init = torch.cat([cube_states[:, :3], cube_rpy], dim=1).float()
    base_n, n_grasps = grasps.shape[:2]
    camera_list, object_list = [], []
    for i in range(num_envs):
        height_offset = (0.1 / 23) * ((i % 23) + 1)
        camera_list.append([[-0.3, 2.0, 0.80 + height_offset, 0.0, 0.70, 0.0]] * n_grasps)
        obj = cube_init[i % base_n].clone()
        obj[2] += height_offset
        object_list.append([obj] * n_grasps)
    cameras = torch.tensor(camera_list, dtype=torch.float32)
    objects = torch.stack([torch.stack(items) for items in object_list])
    return cameras, torch.stack([grasps[i % base_n] for i in range(num_envs)]), objects


def main(role):
    args = get_args(role)
    # Isaac Gym's native binding must be imported before torch.
    from isaacgym import gymapi
    import random
    import numpy as np
    import torch
    import yaml
    from tqdm import trange
    from types import SimpleNamespace
    from environment import B1Z1PickMulti, TerrainConfig
    from models import TeacherPolicy, StudentPolicy

    for path in (args.checkpoint, args.low_policy_path):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    def seed():
        random.seed(43)
        np.random.seed(43)
        torch.manual_seed(43)
        torch.cuda.manual_seed(43)
        torch.cuda.manual_seed_all(43)

    seed()
    with (ROOT / 'data/eval.yaml').open() as stream:
        cfg = yaml.safe_load(stream)
    cfg['env']['asset']['assetRoot'] = str(ROOT / 'data/asset')
    cfg['env']['D1_bench_task_level'] = args.bench_task_level
    cfg['env']['numEnvs'] = 800 if role == 'teacher' else 200
    cfg['env']['globalStepCounter'] = 120000 if role == 'teacher' else 240000
    cfg['env']['low_policy_path'] = args.low_policy_path
    cfg['env']['smallValueSetZero'] = args.small_value_set_zero
    cfg['sensor']['enableCamera'] = role == 'student'
    cameras, grasps, objects = grasp_tensors(cfg['env']['numEnvs'])
    env = B1Z1PickMulti(
        cfg=cfg, rl_device=args.rl_device, sim_device=args.sim_device,
        graphics_device_id=-1, headless=True, use_roboinfo=True,
        observe_gait_commands=True, rand_control=True, eval=True,
        robot_start_pose=(-0.85, 0, 0.55) if role == 'teacher' else (-1.5, 0, 0.55),
        camera_6p_tensor=cameras, grasp_cv_tensor=grasps, cube_init_tensor=objects,
        intervel=23, arm_kp=40, arm_kd=2,
        cfg_terrain=SimpleNamespace(terrain=TerrainConfig()),
    )
    if role == 'teacher':
        policy = TeacherPolicy(env.observation_space, env.action_space, env.rl_device,
                               1024, 128, cameras, grasps, objects)
    else:
        policy = StudentPolicy(env.observation_space, env.action_space, env.rl_device)
        # The original student entrypoint reseeds when importing the teacher.
        seed()
    checkpoint = torch.load(args.checkpoint, map_location=env.rl_device)
    policy.load_state_dict(checkpoint['policy'], strict=True)
    policy.to(env.rl_device).eval().requires_grad_(False)
    scaler = checkpoint.get('state_preprocessor') if role == 'teacher' else None
    if role == 'teacher' and scaler is None:
        raise KeyError('Teacher checkpoint requires state_preprocessor')
    mean = scaler['running_mean'].float() if scaler is not None else None
    variance = scaler['running_variance'].float() if scaler is not None else None
    states = env.reset()
    with torch.no_grad():
        # These are the original play-loop lengths, not training timesteps.
        for _ in trange(50000 if role == 'teacher' else 14000):
            inputs = states['obs'] if role == 'teacher' else states['states']
            if scaler is not None:
                inputs = torch.clamp((inputs - mean) / (torch.sqrt(variance) + 1e-8), -5.0, 5.0)
            actions = policy.compute({'states': inputs}, 'policy')[0]
            states, _, done, _ = env.step(actions)
            if done.any():
                states = env.reset()
