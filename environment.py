# Copyright (c) 2018-2023, NVIDIA Corporation
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import os
import time
import random
import sys
import abc
from abc import ABC
from collections import defaultdict, deque
from datetime import datetime
from os.path import join
from typing import Dict, Any, Tuple, List, Set
from types import SimpleNamespace
import numpy as np
from isaacgym import gymapi, gymtorch, gymutil, terrain_utils
from isaacgym.torch_utils import *
import torch
from torch import Tensor
from torchvision import transforms
import gym
from gym import spaces
from termcolor import cprint
from pydelatin import Delatin
from models import ActorCritic
EXISTING_SIM = None
SCREEN_CAPTURE_RESOLUTION = (1024, 768)
LIN_VEL_X_CLIP = 0.15
ANG_VEL_YAW_CLIP = 0.35
ANG_VEL_PITCH_CLIP = 0.35
GAIT_WAIT_TIME = 35
LEGACY_9D = 'legacy_9d'
LOW_VARIANT_LEGACY_3D = 'legacy_3d'

def validate_low_policy_variant(variant):
    assert variant == '3d_m_a2b'

def validate_action_layout(layout):
    assert layout == 'legacy_9d'

class TerrainConfig:
    mesh_type = 'trimesh'
    hf2mesh_method = 'fast'
    max_error = 0.1
    horizontal_scale = 0.05
    vertical_scale = 0.005
    border_size = 25
    height = [0.0, 0.1]
    gap_size = [0.02, 0.1]
    stepping_stone_distance = [0.02, 0.08]
    downsampled_scale = 0.075
    curriculum = False
    all_vertical = False
    no_flat = True
    static_friction = 1.0
    dynamic_friction = 1.0
    restitution = 0.0
    measure_heights = True
    measured_points_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    measured_points_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    selected = False
    terrain_kwargs = None
    max_init_terrain_level = 5
    terrain_length = 8.0
    terrain_width = 8.0
    num_rows = 10
    num_cols = 20
    terrain_dict = {'smooth slope': 0.0, 'rough slope up': 0.0, 'rough slope down': 0.0, 'rough stairs up': 0.0, 'rough stairs down': 0.0, 'discrete': 0.0, 'stepping stones': 0.0, 'gaps': 0.0, 'rough flat': 1.0, 'pit': 0.0, 'wall': 0.0}
    terrain_proportions = list(terrain_dict.values())
    slope_treshold = None
    origin_zero_z = False

class Terrain:

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.type = cfg.mesh_type
        if self.type in ['none', 'plane']:
            return
        self.env_length = cfg.terrain_length
        self.env_width = cfg.terrain_width
        cfg.terrain_proportions = np.array(cfg.terrain_proportions) / np.sum(cfg.terrain_proportions)
        self.cfg.num_sub_terrains = cfg.num_rows * cfg.num_cols
        self.env_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3))
        self.width_per_env_pixels = int(self.env_width / cfg.horizontal_scale)
        self.length_per_env_pixels = int(self.env_length / cfg.horizontal_scale)
        self.border = int(cfg.border_size / self.cfg.horizontal_scale)
        self.tot_cols = int(cfg.num_cols * self.width_per_env_pixels) + 2 * self.border
        self.tot_rows = int(cfg.num_rows * self.length_per_env_pixels) + 2 * self.border
        self.height_field_raw = np.zeros((self.tot_rows, self.tot_cols), dtype=np.int16)
        self.curiculum(random=True)
        if self.type == 'trimesh':
            print('Converting heightmap to trimesh...')
            if cfg.hf2mesh_method == 'grid':
                self.vertices, self.triangles = terrain_utils.convert_heightfield_to_trimesh(self.height_field_raw, self.cfg.horizontal_scale, self.cfg.vertical_scale, self.cfg.slope_treshold)
            else:
                assert cfg.hf2mesh_method == 'fast', 'Height field to mesh method must be grid or fast'
                self.vertices, self.triangles = convert_heightfield_to_trimesh_delatin(self.height_field_raw, self.cfg.horizontal_scale, self.cfg.vertical_scale, max_error=cfg.max_error)
            print('Created {} vertices'.format(self.vertices.shape[0]))
            print('Created {} triangles'.format(self.triangles.shape[0]))

    def curiculum(self, random=False):
        for j in range(self.cfg.num_cols):
            for i in range(self.cfg.num_rows):
                difficulty = i / (self.cfg.num_rows - 1)
                choice = j / self.cfg.num_cols + 0.001
                if random:
                    terrain = self.make_terrain(choice, np.random.uniform(0, 1))
                else:
                    terrain = self.make_terrain(choice, difficulty)
                self.add_terrain_to_map(terrain, i, j)

    def add_roughness(self, terrain, difficulty=1):
        max_height = (self.cfg.height[1] - self.cfg.height[0]) * difficulty + self.cfg.height[0]
        height = random.uniform(self.cfg.height[0], max_height)
        terrain_utils.random_uniform_terrain(terrain, min_height=-height, max_height=height, step=0.005, downsampled_scale=self.cfg.downsampled_scale)

    def make_terrain(self, choice, difficulty):
        terrain = terrain_utils.SubTerrain('terrain', width=self.width_per_env_pixels, length=self.length_per_env_pixels, vertical_scale=self.cfg.vertical_scale, horizontal_scale=self.cfg.horizontal_scale)
        self.add_roughness(terrain)
        return terrain

    def add_terrain_to_map(self, terrain, row, col):
        i = row
        j = col
        start_x = self.border + i * self.length_per_env_pixels
        end_x = self.border + (i + 1) * self.length_per_env_pixels
        start_y = self.border + j * self.width_per_env_pixels
        end_y = self.border + (j + 1) * self.width_per_env_pixels
        self.height_field_raw[start_x:end_x, start_y:end_y] = terrain.height_field_raw
        env_origin_x = (i + 0.5) * self.env_length
        env_origin_y = (j + 0.5) * self.env_width
        x1 = int((self.env_length / 2.0 - 1) / terrain.horizontal_scale)
        x2 = int((self.env_length / 2.0 + 1) / terrain.horizontal_scale)
        y1 = int((self.env_width / 2.0 - 1) / terrain.horizontal_scale)
        y2 = int((self.env_width / 2.0 + 1) / terrain.horizontal_scale)
        if self.cfg.origin_zero_z:
            env_origin_z = 0
        else:
            env_origin_z = np.max(terrain.height_field_raw[x1:x2, y1:y2]) * terrain.vertical_scale
        self.env_origins[i, j] = [env_origin_x, env_origin_y, env_origin_z]

def convert_heightfield_to_trimesh_delatin(height_field_raw, horizontal_scale, vertical_scale, max_error=0.01):
    mesh = Delatin(np.flip(height_field_raw, axis=1).T, z_scale=vertical_scale, max_error=max_error)
    vertices = np.zeros_like(mesh.vertices)
    vertices[:, :2] = mesh.vertices[:, :2] * horizontal_scale
    vertices[:, 2] = mesh.vertices[:, 2]
    return (vertices, mesh.triangles)

@torch.jit.script
def quat_rotate_inverse_batched(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_w = q[..., -1]
    q_vec = q[..., :3]
    a = v * (2.0 * q_w ** 2 - 1.0).unsqueeze(-1)
    b = torch.cross(q_vec, v, dim=-1) * q_w.unsqueeze(-1) * 2.0
    c = q_vec * torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0
    return a - b + c

@torch.jit.script
def quat_to_euler_zyx(quats):
    quats = quats / torch.norm(quats, dim=-1, keepdim=True)
    x, y, z, w = (quats[..., 0], quats[..., 1], quats[..., 2], quats[..., 3])
    r11 = 1 - 2 * (y ** 2 + z ** 2)
    r21 = 2 * (x * y + w * z)
    r31 = 2 * (x * z - w * y)
    r32 = 2 * (y * z + w * x)
    r33 = 1 - 2 * (x ** 2 + y ** 2)
    r31 = torch.clamp(r31, -1.0, 1.0)
    pitch = -torch.asin(r31)
    cos_theta = torch.cos(pitch)
    cos_theta = torch.clamp(cos_theta, min=1e-06)
    yaw = torch.atan2(r21 / cos_theta, r11 / cos_theta)
    roll = torch.atan2(r32 / cos_theta, r33 / cos_theta)
    mask = torch.abs(r31) > 0.9999
    yaw = torch.where(mask, torch.zeros_like(yaw), yaw)
    roll = torch.where(mask, torch.atan2(-r21, r11), roll)
    euler_angles = torch.stack([yaw, pitch, roll], dim=-1)
    euler_angles = torch.nan_to_num(euler_angles, nan=0.0, posinf=torch.pi, neginf=-torch.pi)
    return euler_angles

def compute_manipulability(arm_jacobian, eps=1e-06):
    if arm_jacobian.dim() != 3:
        raise ValueError('arm_jacobian must have shape [B, M, N]')
    singular_values = torch.linalg.svdvals(arm_jacobian)
    eta = torch.prod(torch.clamp(singular_values, min=eps), dim=-1, keepdim=True)
    return torch.nan_to_num(eta, nan=0.0, posinf=0.0, neginf=0.0)

def compute_m_a2b(arm_action_chunk, arm_jacobian, eps=1e-06):
    if arm_action_chunk.dim() != 3 or arm_action_chunk.shape[-1] != 6:
        raise ValueError('arm_action_chunk must have shape [B, H, 6]')
    if arm_jacobian.shape[0] != arm_action_chunk.shape[0]:
        raise ValueError('arm_action_chunk and arm_jacobian batch sizes must match')
    delta_p = arm_action_chunk[..., :3]
    delta_p_bar = delta_p.mean(dim=1)
    action_amplitude = torch.linalg.norm(delta_p, dim=-1).sum(dim=1, keepdim=True)
    eta_manip = compute_manipulability(arm_jacobian, eps=eps)
    return torch.cat([delta_p_bar, action_amplitude, eta_manip], dim=-1)

class PredictPoint:

    def __init__(self, camera_tensor, grasp_tensor, obj_init_tensor, device='cpu'):
        if torch.isnan(grasp_tensor).any() or torch.isinf(grasp_tensor).any():
            raise ValueError('NaN or inf in grasp_tensor')
        for i in range(grasp_tensor.shape[0]):
            for j in range(grasp_tensor.shape[1]):
                R_mat = grasp_tensor[i, j, :3, :3]
                identity = torch.matmul(R_mat.T, R_mat)
                if not torch.allclose(identity, torch.eye(3, device=R_mat.device), atol=0.001):
                    print('Non-orthogonal grasp_cv rotation:', R_mat)
                    raise ValueError('grasp_cv rotation is not orthogonal')
        self.device = device
        self.N = camera_tensor.shape[0]
        self.n = camera_tensor.shape[1]
        self.camera_pos = camera_tensor[:, :, :3].to(device)
        self.camera_rpy = camera_tensor[:, :, 3:].to(device)
        self.grasp_cv = grasp_tensor.to(device)
        self.obj_pos_init = obj_init_tensor[:, :, :3].to(device)
        self.obj_rpy_init = obj_init_tensor[:, :, 3:].to(device)
        self.T_cv_to_isaac = torch.tensor([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=torch.float32, device=self.device)
        self.Rx_rot = torch.tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=torch.float32, device=self.device)
        self.Rz_rot = torch.tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=torch.float32, device=self.device)
        print(f'!!!!!!!! start to initialize predictpoint !!!!!!!!!!!! ')
        self.T_grasp_in_obj = []
        for i in range(self.N):
            T_grasp_in_obj_i = []
            for j in range(self.n):
                T_cam_world = self._make_transform(self.camera_pos[i, j], self.camera_rpy[i, j])
                T_grasp_cam = self.T_cv_to_isaac @ self.grasp_cv[i, j]
                T_grasp_world = T_cam_world @ T_grasp_cam
                T_obj_world = self._make_transform(self.obj_pos_init[i, j], self.obj_rpy_init[i, j])
                T_obj_world_inv = self._invert_transform(T_obj_world)
                T_grasp_obj = T_obj_world_inv @ T_grasp_world
                R_mat = T_grasp_obj[:3, :3]
                identity = torch.matmul(R_mat.T, R_mat)
                if not torch.allclose(identity, torch.eye(3, device=R_mat.device), atol=0.001):
                    print('Non-orthogonal T_grasp_obj rotation:', R_mat)
                    print('camera_rpy:', self.camera_rpy[i, j], 'obj_rpy_init:', self.obj_rpy_init[i, j])
                    raise ValueError('T_grasp_obj rotation is not orthogonal')
                T_grasp_in_obj_i.append(T_grasp_obj)
            self.T_grasp_in_obj.append(torch.stack(T_grasp_in_obj_i, dim=0))
        self.T_grasp_in_obj = torch.stack(self.T_grasp_in_obj, dim=0)
        print(f'!!!!!!!! finish initialize predictpoint !!!!!!!!!!!! ')

    def _invert_transform(self, T):
        R_mat = T[:3, :3]
        t = T[:3, 3]
        T_inv = torch.eye(4, dtype=torch.float32, device=self.device)
        T_inv[:3, :3] = R_mat.T
        T_inv[:3, 3] = -R_mat.T @ t
        return T_inv

    def _make_transform(self, pos, rpy):
        R_mat = self._rpy_to_matrix(rpy)
        T = torch.eye(4, dtype=torch.float32, device=self.device)
        T[:3, :3] = R_mat
        T[:3, 3] = pos
        return T

    def _batch_make_transform(self, pos_tensor, rpy_tensor):
        assert pos_tensor.shape[0] == rpy_tensor.shape[0], 'Position and RPY batch size must match'
        B = pos_tensor.shape[0]
        if pos_tensor.ndim == 3:
            n = pos_tensor.shape[1]
            pos_tensor = pos_tensor.view(B * n, 3)
            rpy_tensor = rpy_tensor.view(B * n, 3)
            rot_mats = self._rpy_to_matrix(rpy_tensor)
            rot_mats = rot_mats.view(B, n, 3, 3)
            T = torch.eye(4, device=pos_tensor.device, dtype=pos_tensor.dtype).unsqueeze(0).unsqueeze(0).repeat(B, n, 1, 1)
            T[:, :, :3, :3] = rot_mats
            T[:, :, :3, 3] = pos_tensor.view(B, n, 3)
        else:
            rot_mats = self._rpy_to_matrix(rpy_tensor)
            T = torch.eye(4, device=pos_tensor.device, dtype=pos_tensor.dtype).unsqueeze(0).repeat(B, 1, 1)
            T[:, :3, :3] = rot_mats
            T[:, :3, 3] = pos_tensor
        return T

    def _rpy_to_matrix(self, rpy_tensor):
        if rpy_tensor.ndim == 1:
            rpy_tensor = rpy_tensor.unsqueeze(0)
        roll, pitch, yaw = (rpy_tensor[:, 0], rpy_tensor[:, 1], rpy_tensor[:, 2])
        cos_r = torch.cos(roll)
        sin_r = torch.sin(roll)
        cos_p = torch.cos(pitch)
        sin_p = torch.sin(pitch)
        cos_y = torch.cos(yaw)
        sin_y = torch.sin(yaw)
        Rz = torch.stack([torch.stack([cos_y, -sin_y, torch.zeros_like(yaw)], dim=-1), torch.stack([sin_y, cos_y, torch.zeros_like(yaw)], dim=-1), torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), torch.ones_like(yaw)], dim=-1)], dim=-2)
        Ry = torch.stack([torch.stack([cos_p, torch.zeros_like(pitch), sin_p], dim=-1), torch.stack([torch.zeros_like(pitch), torch.ones_like(pitch), torch.zeros_like(pitch)], dim=-1), torch.stack([-sin_p, torch.zeros_like(pitch), cos_p], dim=-1)], dim=-2)
        Rx = torch.stack([torch.stack([torch.ones_like(roll), torch.zeros_like(roll), torch.zeros_like(roll)], dim=-1), torch.stack([torch.zeros_like(roll), cos_r, -sin_r], dim=-1), torch.stack([torch.zeros_like(roll), sin_r, cos_r], dim=-1)], dim=-2)
        rot_mats = Rz @ Ry @ Rx
        return rot_mats

    def get_grasp_world(self, obj_tensor, env_ids):
        xyz_tensor, rpy_tensor = (obj_tensor[:, :3], obj_tensor[:, 3:])
        T_obj_world = self._batch_make_transform(xyz_tensor, rpy_tensor)
        T_grasp_in_obj = self.T_grasp_in_obj[env_ids]
        T_grasp_world = T_obj_world.unsqueeze(1) @ T_grasp_in_obj
        xyz, rpy = self.decompose_pose_to_xyz_rpy(T_grasp_world, order='xyz')
        return (xyz, rpy)

    def decompose_pose_to_xyz_rpy(self, T, order='xyz'):
        batch_shape = T.shape[:-2]
        T = T.view(-1, 4, 4)
        xyz = T[:, :3, 3]
        R = T[:, :3, :3] @ self.Rx_rot @ self.Rz_rot @ self.Rx_rot
        if order == 'xyz':
            input_asin = torch.clamp(-R[:, 2, 0], -1.0, 1.0)
            pitch = torch.asin(input_asin)
            cos_pitch = torch.cos(pitch)
            gimbal_lock = torch.abs(cos_pitch) < 1e-06
            rpy = torch.zeros((R.shape[0], 3), device=R.device, dtype=R.dtype)
            not_gimbal_lock = ~gimbal_lock
            if not_gimbal_lock.any():
                roll = torch.atan2(R[not_gimbal_lock, 2, 1], R[not_gimbal_lock, 2, 2])
                yaw = torch.atan2(R[not_gimbal_lock, 1, 0], R[not_gimbal_lock, 0, 0])
                rpy[not_gimbal_lock, 0] = roll
                rpy[not_gimbal_lock, 1] = pitch[not_gimbal_lock]
                rpy[not_gimbal_lock, 2] = yaw
            if gimbal_lock.any():
                roll = torch.atan2(-R[gimbal_lock, 0, 1], R[gimbal_lock, 0, 2])
                rpy[gimbal_lock, 0] = roll
                rpy[gimbal_lock, 1] = pitch[gimbal_lock]
                rpy[gimbal_lock, 2] = 0.0
        elif order == 'zyx':
            input_asin = torch.clamp(R[:, 0, 2], -1.0, 1.0)
            pitch = torch.asin(-input_asin)
            cos_pitch = torch.cos(pitch)
            gimbal_lock = torch.abs(cos_pitch) < 1e-06
            rpy = torch.zeros((R.shape[0], 3), device=R.device, dtype=R.dtype)
            not_gimbal_lock = ~gimbal_lock
            if not_gimbal_lock.any():
                yaw = torch.atan2(R[not_gimbal_lock, 1, 0], R[not_gimbal_lock, 0, 0])
                roll = torch.atan2(R[not_gimbal_lock, 2, 1], R[not_gimbal_lock, 2, 2])
                rpy[not_gimbal_lock, 0] = roll
                rpy[not_gimbal_lock, 1] = pitch[not_gimbal_lock]
                rpy[not_gimbal_lock, 2] = yaw
            if gimbal_lock.any():
                yaw = torch.atan2(-R[gimbal_lock, 1, 2], R[gimbal_lock, 1, 1])
                rpy[gimbal_lock, 0] = 0.0
                rpy[gimbal_lock, 1] = pitch[gimbal_lock]
                rpy[gimbal_lock, 2] = yaw
        else:
            raise ValueError(f'Unsupported rotation order: {order}')
        xyz = xyz.view(*batch_shape, 3)
        rpy = rpy.view(*batch_shape, 3)
        return (xyz, rpy)

def _create_sim_once(gym, *args, **kwargs):
    global EXISTING_SIM
    if EXISTING_SIM is not None:
        return EXISTING_SIM
    else:
        EXISTING_SIM = gym.create_sim(*args, **kwargs)
        return EXISTING_SIM

class Env:

    def __init__(self, config: Dict[str, Any], rl_device: str, sim_device: str, graphics_device_id: int, headless: bool):
        split_device = sim_device.split(':')
        self.device_type = split_device[0]
        self.device_id = int(split_device[1]) if len(split_device) > 1 else 0
        self.device = 'cpu'
        if config['sim']['use_gpu_pipeline']:
            if self.device_type.lower() == 'cuda' or self.device_type.lower() == 'gpu':
                self.device = 'cuda' + ':' + str(self.device_id)
            else:
                print('GPU Pipeline can only be used with GPU simulation. Forcing CPU Pipeline.')
                config['sim']['use_gpu_pipeline'] = False
        self.rl_device = rl_device
        enable_camera_sensors = config.get('enableCameraSensors', False)
        if enable_camera_sensors == False:
            pass
        self.num_environments = config['env']['numEnvs']
        self.img_num_observations = config['env'].get('img_numObservations', 0)
        self.num_observations = config['env'].get('numObservations', 0)
        self.num_states = config['env'].get('numStates', 0)
        self.obs_space = spaces.Box(np.ones(self.num_obs) * -np.Inf, np.ones(self.num_obs) * np.Inf)
        self.num_actions = config['env']['numActions']
        self.control_freq_inv = config['env'].get('controlFrequencyInv', 1)
        self.act_space = spaces.Box(np.ones(self.num_actions) * -1.0, np.ones(self.num_actions) * 1.0)
        self.clip_obs = config['env'].get('clipObservations', np.Inf)
        self.clip_actions = config['env'].get('clipActions', np.Inf)

    @property
    def observation_space(self) -> gym.Space:
        return self.obs_space

    @property
    def action_space(self) -> gym.Space:
        return self.act_space

    @property
    def num_envs(self) -> int:
        return self.num_environments

    @property
    def num_acts(self) -> int:
        return self.num_actions

    @property
    def num_obs(self) -> int:
        return self.num_observations

    @property
    def img_num_obs(self) -> int:
        return self.img_num_observations

class VecTask(Env):
    metadata = {'render.modes': ['human', 'rgb_array'], 'video.frames_per_second': 24}

    def __init__(self, config, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture: bool=False, force_render: bool=False, *args, **kwargs):
        super().__init__(config, rl_device, sim_device, graphics_device_id, headless)
        self.sim_params = self.__parse_sim_params(self.cfg['physics_engine'], self.cfg['sim'])
        if self.cfg['physics_engine'] == 'physx':
            self.physics_engine = gymapi.SIM_PHYSX
        elif self.cfg['physics_engine'] == 'flex':
            self.physics_engine = gymapi.SIM_FLEX
        else:
            msg = f"Invalid physics engine backend: {self.cfg['physics_engine']}"
            raise ValueError(msg)
        self.dt: float = self.sim_params.dt
        torch._C._jit_set_profiling_mode(False)
        torch._C._jit_set_profiling_executor(False)
        self.gym = gymapi.acquire_gym()
        self.dr_randomizations = {}
        self.extern_actor_params = {}
        for env_id in range(self.num_envs):
            self.extern_actor_params[env_id] = None
        self.create_sim()
        self.gym.prepare_sim(self.sim)
        self.set_viewer()
        self.allocate_buffers()
        self.obs_dict = {}

    def set_viewer(self):
        pass

    def allocate_buffers(self):
        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=torch.float)
        self.states_buf = torch.zeros((self.num_envs, self.num_states), device=self.device, dtype=torch.float)
        self.rew_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        self.reset_buf = torch.ones(self.num_envs, device=self.device, dtype=torch.long)
        self.timeout_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.progress_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.extras = {}

    def create_sim(self, compute_device: int, graphics_device: int, physics_engine, sim_params: gymapi.SimParams):
        print(f'graphics_device is {graphics_device}')
        sim = _create_sim_once(self.gym, compute_device, graphics_device, physics_engine, sim_params)
        if sim is None:
            print('*** Failed to create sim')
            quit()
        return sim

    def get_state(self):
        return torch.clamp(self.states_buf, -self.clip_obs, self.clip_obs).to(self.rl_device)

    def reset(self):
        self.obs_dict['obs'] = torch.clamp(self.obs_buf, -self.clip_obs, self.clip_obs).to(self.rl_device)
        if self.num_states > 0:
            self.obs_dict['states'] = self.get_state()
        return self.obs_dict

    def render(self, mode='rgb_array'):
        pass

    def __parse_sim_params(self, physics_engine: str, config_sim: Dict[str, Any]) -> gymapi.SimParams:
        sim_params = gymapi.SimParams()
        if config_sim['up_axis'] not in ['z', 'y']:
            msg = f"Invalid physics up-axis: {config_sim['up_axis']}"
            print(msg)
            raise ValueError(msg)
        sim_params.dt = config_sim['dt']
        sim_params.num_client_threads = config_sim.get('num_client_threads', 0)
        sim_params.use_gpu_pipeline = config_sim['use_gpu_pipeline']
        sim_params.substeps = config_sim.get('substeps', 2)
        if config_sim['up_axis'] == 'z':
            sim_params.up_axis = gymapi.UP_AXIS_Z
        else:
            sim_params.up_axis = gymapi.UP_AXIS_Y
        sim_params.gravity = gymapi.Vec3(*config_sim['gravity'])
        if physics_engine == 'physx':
            if 'physx' in config_sim:
                for opt in config_sim['physx'].keys():
                    if opt == 'contact_collection':
                        setattr(sim_params.physx, opt, gymapi.ContactCollection(config_sim['physx'][opt]))
                    else:
                        setattr(sim_params.physx, opt, config_sim['physx'][opt])
        elif 'flex' in config_sim:
            for opt in config_sim['flex'].keys():
                setattr(sim_params.flex, opt, config_sim['flex'][opt])
        return sim_params

@torch.jit.script
def torch_rand_int(lower: int, upper: int, shape: Tuple[int, int], device: str) -> Tensor:
    return torch.randint(lower, upper, shape, device=device)

class B1Z1Base(VecTask):

    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless, rand_control=False, num_gripper_dof=1, *args, **kwargs):
        self.cfg = cfg
        validate_low_policy_variant('3d_m_a2b')
        validate_action_layout('legacy_9d')
        self.num_features = 0
        self.rand_control = rand_control
        self.num_gripper_dof = num_gripper_dof
        self.one_img_features = self.cfg['sensor']['onboard_camera']['resolution'][1] * self.cfg['sensor']['onboard_camera']['resolution'][0] * 4
        self.camera_history_len = 3
        self.table_level = 'Level01'
        self.table_level = self.cfg['env']['D1_bench_task_level']
        cprint(f'[ DQ_Bench ] Task_Level : {self.table_level} !', 'red')
        self.num_torques = 18
        if sim_device == 'cpu':
            self.sim_id = 0
        else:
            self.sim_id = int(sim_device.split(':')[1])
        print('camera mode is', 'full')
        self.max_episode_length = self.cfg['env']['maxEpisodeLength']
        self.control_freq_low_init = self.cfg['env'].get('controlFrequencyLow', 7)
        self.control_freq_low = self.control_freq_low_init
        self.hold_steps = self.cfg['env'].get('holdSteps', 10)
        self.img_delay_frame = self.cfg['env'].get('imgDelayFrame', 5)
        self.enable_camera = self.cfg['sensor'].get('enableCamera', False)
        self.depth_clip_lower = self.cfg['sensor'].get('depth_clip_lower', 0.15)
        if self.enable_camera and self.img_delay_frame:
            assert self.img_delay_frame <= self.control_freq_low, 'control_freq_low < img_delay_frame, may have bug when get imgs'
        if self.enable_camera:
            self.resize_transform = transforms.Resize((self.cfg['sensor']['resized_resolution'][1], self.cfg['sensor']['resized_resolution'][0]))
        if self.enable_camera and self.cfg['env']['numEnvs'] > 40:
            self.cfg['env']['numEnvs'] = self.cfg['env']['numEnvs']
            print('camera_num_envs is', cfg['env']['numEnvs'])
        self._extra_env_settings()
        self._setup_obs_and_action_info()
        super().__init__(cfg, rl_device, sim_device, graphics_device_id, headless, *args, virtual_screen_capture=False, force_render=False, **kwargs)
        self.low_level_policy = self._load_low_level_model()
        self.dt = self.control_freq_inv * self.sim_params.dt
        self._init_tensors()
        self.global_step_counter = cfg['env'].get('globalStepCounter', 0)
        self.local_step_counter = 0

    def _extra_env_settings(self):
        pass

    def _setup_obs_and_action_info(self, removed_dim, num_action=9, num_obs=38):
        _num_action = 9 if num_action == 9 else num_action
        _num_obs = num_obs + (3 - 3) + _num_action + 0
        _num_obs += 24
        self.cfg['env']['img_numObservations'] = _num_obs
        self.cfg['env']['numObservations'] = _num_obs
        self.cfg['env']['numActions'] = _num_action
        if self.enable_camera:
            _num_states = self.cfg['sensor']['resized_resolution'][0] * self.cfg['sensor']['resized_resolution'][1] * self.camera_history_len * 4 + (_num_obs - removed_dim) - self.num_features
            self.cfg['env']['numStates'] = _num_states

    def _process_rigid_body_props(self, props, i):
        rng_mass = [0.0, 15.0]
        rand_mass = np.random.uniform(rng_mass[0], rng_mass[1])
        props[1].mass += rand_mass
        rng_com_x = [-0.1, 0.1]
        rng_com_y = [-0.1, 0.1]
        rng_com_z = [-0.1, 0.1]
        rand_com = np.random.uniform([rng_com_x[0], rng_com_y[0], rng_com_z[0]], [rng_com_x[1], rng_com_y[1], rng_com_z[1]], size=(3,))
        props[1].com += gymapi.Vec3(*rand_com)
        return props

    def _init_tensors(self):
        self.cat_forward_camera_RGBD_flatten_tensor = torch.zeros(self.num_envs, self.one_img_features, device=self.device)
        self.table_commands = torch.zeros(self.num_envs, 6, dtype=torch.float, device=self.device, requires_grad=False)
        self.table_z_lower = torch.ones(self.num_envs, device=self.device) * 0.2
        self.table_z_upper = torch.ones(self.num_envs, device=self.device) * 0.9
        self.vel_line_z = torch.rand(self.num_envs, device=self.device) * -0.0008 / 7 * 8 + 0.0004 / 7 * 8
        self.vel_line_z_fix = torch.full((self.num_envs,), 0.0002222 / 7 * 8, device=self.device)
        self.lin_circle_select = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.num_steps_to_change_mode = torch.zeros(self.num_envs, device=self.device)
        self.increase_to_change_step = torch.ones(self.num_envs, device=self.device)
        self.rand_change_step = torch.randint(low=40, high=60, size=(self.num_envs,), device=self.device)
        rand_sign = torch.randint(0, 2, (self.num_envs,), device=self.device) * 2 - 1
        rand_magnitude = torch.rand(self.num_envs, device=self.device) * (0.15 - 0.0) + 0
        rand_magnitude_level02 = torch.rand(self.num_envs, device=self.device) * (0.3 - 0.15) + 0.15
        rand_magnitude_level03 = torch.rand(self.num_envs, device=self.device) * (0.212 - 0) + 0
        self.vel_line_forward_y = rand_sign * rand_magnitude
        self.vel_line_forward_y_level02 = rand_sign * rand_magnitude_level02
        self.vel_line_forward_y_level03 = rand_sign * rand_magnitude_level03
        self.vel_line_forward_x = torch.rand(self.num_envs, device=self.device) * (-0.212 - 0.212) + 0.212
        self.vel_angular_yaw = torch.rand(self.num_envs, device=self.device) * (-0.3 - 0.3) + 0.3
        self.one_epoch_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        self.episode_step_sum = torch.zeros(self.num_envs, device=self.device, dtype=torch.float64)
        self.surpass_dist_flag = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        self._actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        self._dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        self._rigid_body_state = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self._contact_force_tensor = self.gym.acquire_net_contact_force_tensor(self.sim)
        self._jacobian_tensor = self.gym.acquire_jacobian_tensor(self.sim, 'robot')
        self._force_sensor_tensor = self.gym.acquire_force_sensor_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_jacobian_tensors(self.sim)
        self.gym.refresh_force_sensor_tensor(self.sim)
        self._root_states = gymtorch.wrap_tensor(self._actor_root_state)
        self._robot_root_states = self._root_states.view(self.num_envs, self.num_actors, self._actor_root_state.shape[-1])[..., 0, :]
        self._initial_robot_root_states = self._robot_root_states.clone()
        self._initial_robot_root_states[:, 7:13] = 0.0
        self._robot_actor_ids = self.num_actors * torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._dof_state = gymtorch.wrap_tensor(self._dof_state_tensor)
        self.dof_per_env = self._dof_state.shape[0] // self.num_envs
        self._dof_pos = self._dof_state.view(self.num_envs, self.dof_per_env, 2)[..., :self.num_dofs, 0]
        self._dof_vel = self._dof_state.view(self.num_envs, self.dof_per_env, 2)[..., :self.num_dofs, 1]
        self._initial_dof_pos = self._dof_pos.clone()
        self._initial_dof_vel = self._dof_vel.clone()
        self._rigid_body_state = gymtorch.wrap_tensor(self._rigid_body_state)
        bodies_per_env = self._rigid_body_state.shape[0] // self.num_envs
        rigid_body_state_reshaped = self._rigid_body_state.view(self.num_envs, bodies_per_env, 13)[..., :, :]
        self._rigid_body_pos = rigid_body_state_reshaped[..., 0:3]
        self._rigid_body_rot = rigid_body_state_reshaped[..., 3:7]
        self._rigid_body_vel = rigid_body_state_reshaped[..., 7:10]
        self._rigid_body_ang_vel = rigid_body_state_reshaped[..., 10:13]
        self.jacobian_whole = gymtorch.wrap_tensor(self._jacobian_tensor)
        self.gripper_idx = self.gym.find_actor_rigid_body_index(self.envs[0], self.robot_handles[0], 'ee_gripper_link', gymapi.DOMAIN_ENV)
        self.ee_j_eef = self.jacobian_whole[:, self.gripper_idx, :6, -(6 + self.num_gripper_dof):-self.num_gripper_dof]
        self.ee_pos = rigid_body_state_reshaped[:, self.gripper_idx, 0:3]
        self.ee_orn = rigid_body_state_reshaped[:, self.gripper_idx, 3:7]
        self.wrist_idx = self.gym.find_actor_rigid_body_index(self.envs[0], self.robot_handles[0], 'link06', gymapi.DOMAIN_ENV)
        self.flange_idx = self.gym.find_actor_rigid_body_index(self.envs[0], self.robot_handles[0], 'link05', gymapi.DOMAIN_ENV)
        gripper_contact_indices = [self.gym.find_actor_rigid_body_index(self.envs[0], self.robot_handles[0], body_name, gymapi.DOMAIN_ENV) for body_name in ('gripperStator', 'gripperMover', 'link06')]
        self.gripper_dof_pos = torch.zeros(self.num_envs, self.num_gripper_dof, device=self.device)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)
        self.actions = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)
        self.clipped_actions = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)
        contact_force_tensor = gymtorch.wrap_tensor(self._contact_force_tensor)
        self.force_sensor_tensor = gymtorch.wrap_tensor(self._force_sensor_tensor).view(self.num_envs, -1, 6)
        self.foot_contacts_from_sensor = self.force_sensor_tensor.norm(dim=-1) > 2.0
        self._terminate_buf = torch.ones(self.num_envs, device=self.device, dtype=torch.long)
        self.reset_buf = self._terminate_buf.clone()
        self.last_low_actions = torch.zeros(self.num_envs, 18, device=self.device, dtype=torch.float32)
        self.commands = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)
        self.m_a2b = torch.zeros(self.num_envs, 5, dtype=torch.float, device=self.device, requires_grad=False)
        self.gripper_control_context = torch.zeros(self.num_envs, 2, dtype=torch.float, device=self.device, requires_grad=False)
        self.empty_grasp_latched = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device, requires_grad=False)
        self.gait_indices = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self.clock_inputs = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False)
        self.gait_wait_timer = torch.zeros(self.num_envs, dtype=torch.int, device=self.device, requires_grad=False)
        self.is_walking = torch.zeros(self.num_envs, dtype=torch.int, device=self.device, requires_grad=False)
        self.low_obs_history_buf = torch.zeros(self.num_envs, 10, self.num_proprio, dtype=torch.float, device=self.device, requires_grad=False)
        self.motor_strength = torch.cat([torch_rand_float(0.7, 1.3, (self.num_envs, 12), device=self.device), torch_rand_float(0.7, 1.3, (self.num_envs, 6), device=self.device)], dim=1)
        low_action_scale = [0.4, 0.45, 0.45] * 2 + [0.4, 0.45, 0.45] * 2 + [2.1, 0.6, 0.6, 0, 0, 0]
        self.low_action_scale = torch.tensor(low_action_scale, device=self.device)
        self.p_gains = torch.zeros(self.num_torques, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains = torch.zeros(self.num_torques, dtype=torch.float, device=self.device, requires_grad=False)
        for i in range(self.num_torques):
            name = self.dof_names[i]
            found = False
            for dof_name in self.cfg['env']['asset']['control']['stiffness'].keys():
                if dof_name in name:
                    self.p_gains[i] = self.cfg['env']['asset']['control']['stiffness'][dof_name]
                    self.d_gains[i] = self.cfg['env']['asset']['control']['damping'][dof_name]
                    found = True
                if not found:
                    self.p_gains[i] = 0.0
                    self.d_gains[i] = 0.0
        self.default_dof_pos_wo_gripper = self._initial_dof_pos[:, :-self.num_gripper_joints]
        self.dof_pos_wo_gripper = self._dof_pos[:, :-self.num_gripper_joints]
        self.dof_vel_wo_gripper = self._dof_vel[:, :-self.num_gripper_joints]
        self.dof_pos_gripper = self._dof_pos[:, -self.num_gripper_joints:]
        self.gripper_torques_zero = torch.zeros(self.num_envs, self.num_gripper_joints, device=self.device, dtype=torch.float32)
        self.curr_ee_goal_cart = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)
        self.ee_goal_global_cart = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)
        self.curr_ee_goal_orn_rpy = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)
        self.ee_goal_global_orn_quat = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)
        self.ee_goal_center_offset = torch.tensor([0.3, 0.0, 0.7], device=self.device).repeat(self.num_envs, 1)
        self.closest_dist = -torch.ones(self.num_envs, device=self.device, dtype=torch.float)
        self.curr_dist = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        self.action_history_buf = torch.zeros(self.num_envs, 3, self.num_actions, device=self.device, dtype=torch.float)
        self.command_history_buf = torch.zeros(self.num_envs, 3, self.num_actions, device=self.device, dtype=torch.float)
        self.episode_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long) - 1
        self.success_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.reach_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.pick_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.camera_sensor_dict = defaultdict(list)
        if self.enable_camera:
            num_channels = 4
            self.camera_history_buf = torch.zeros(self.num_envs, self.camera_history_len, self.cfg['sensor']['resized_resolution'][0] * self.cfg['sensor']['resized_resolution'][1] * num_channels, device=self.device, dtype=torch.float)
            for env_i, env_handle in enumerate(self.envs):
                self.camera_sensor_dict['forward_depth'].append(gymtorch.wrap_tensor(self.gym.get_camera_image_gpu_tensor(self.sim, env_handle, self.camera_handles[env_i][0], gymapi.IMAGE_DEPTH)))
                self.camera_sensor_dict['forward_seg'].append(gymtorch.wrap_tensor(self.gym.get_camera_image_gpu_tensor(self.sim, env_handle, self.camera_handles[env_i][0], gymapi.IMAGE_SEGMENTATION)))
                self.camera_sensor_dict['forward_color'].append(gymtorch.wrap_tensor(self.gym.get_camera_image_gpu_tensor(self.sim, env_handle, self.camera_handles[env_i][0], gymapi.IMAGE_COLOR)))
                self.camera_sensor_dict['wrist_depth'].append(gymtorch.wrap_tensor(self.gym.get_camera_image_gpu_tensor(self.sim, env_handle, self.camera_handles[env_i][1], gymapi.IMAGE_DEPTH)))
                self.camera_sensor_dict['wrist_seg'].append(gymtorch.wrap_tensor(self.gym.get_camera_image_gpu_tensor(self.sim, env_handle, self.camera_handles[env_i][1], gymapi.IMAGE_SEGMENTATION)))
                self.camera_sensor_dict['wirst_color'].append(gymtorch.wrap_tensor(self.gym.get_camera_image_gpu_tensor(self.sim, env_handle, self.camera_handles[env_i][1], gymapi.IMAGE_COLOR)))

    def create_sim(self):
        self.sim = super().create_sim(self.sim_id, self.sim_id, self.physics_engine, self.sim_params)
        self.terrain = Terrain(self.cfg_terrain.terrain)
        self._create_trimesh()
        self._create_ground_plane()
        self._create_envs()
        cube_count = self.gym.get_actor_rigid_body_index(self.envs[0], self.cube_handles[0], 0, gymapi.DOMAIN_SIM)
        print(f'rigid_body count is ', cube_count)
        self.gym.prepare_sim(self.sim)
        return

    def _create_ground_plane(self):
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = 1.0
        plane_params.dynamic_friction = 1.0
        plane_params.restitution = 0.0
        self.gym.add_ground(self.sim, plane_params)
        return

    def _create_trimesh(self):
        tm_params = gymapi.TriangleMeshParams()
        tm_params.nb_vertices = self.terrain.vertices.shape[0]
        tm_params.nb_triangles = self.terrain.triangles.shape[0]
        tm_params.transform.p.x = -self.terrain.cfg.border_size
        tm_params.transform.p.y = -self.terrain.cfg.border_size
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = 1
        tm_params.dynamic_friction = 1
        tm_params.restitution = 0
        print('Adding trimesh to simulation...')
        self.gym.add_triangle_mesh(self.sim, self.terrain.vertices.flatten(order='C'), self.terrain.triangles.flatten(order='C'), tm_params)
        print('Trimesh added')

    def _create_onboard_cameras(self, env_handle, actor_handle, i):
        camera_props = gymapi.CameraProperties()
        camera_props.enable_tensors = True
        camera_props.height = self.cfg['sensor']['onboard_camera']['resolution'][1]
        camera_props.width = self.cfg['sensor']['onboard_camera']['resolution'][0]
        if self.cfg['sensor']['onboard_camera'].get('horizontal_fov', None) is not None:
            camera_props.horizontal_fov = np.random.uniform(self.cfg['sensor']['onboard_camera']['horizontal_fov'][0], self.cfg['sensor']['onboard_camera']['horizontal_fov'][1]) if isinstance(self.cfg['sensor']['onboard_camera']['horizontal_fov'], (list, tuple)) else self.cfg['sensor']['onboard_camera']['horizontal_fov']
        camera_handle = self.gym.create_camera_sensor(env_handle, camera_props)
        local_transform = gymapi.Transform()
        local_pos = self.cfg['sensor']['onboard_camera']['position'].copy()
        local_pos[0] += np.random.uniform(-0.01, 0.01)
        local_pos[1] += np.random.uniform(-0.01, 0.01)
        local_pos[2] += np.random.uniform(-0.01, 0.01)
        local_transform.p = gymapi.Vec3(*local_pos)
        local_rot = self.cfg['sensor']['onboard_camera']['rotation'].copy()
        local_rot[1] += np.random.uniform(-0.087, 0.087)
        local_transform.r = gymapi.Quat.from_euler_zyx(*local_rot)
        self.gym.attach_camera_to_body(camera_handle, env_handle, actor_handle, local_transform, gymapi.FOLLOW_TRANSFORM)
        return camera_handle

    def _create_wrist_cameras(self, env_handle, actor_handle, i):
        wrist_handle = self.gym.find_actor_rigid_body_handle(env_handle, actor_handle, 'link06')
        camera_props = gymapi.CameraProperties()
        camera_props.enable_tensors = True
        camera_props.height = self.cfg['sensor']['wrist_camera']['resolution'][1]
        camera_props.width = self.cfg['sensor']['wrist_camera']['resolution'][0]
        if self.cfg['sensor']['wrist_camera'].get('horizontal_fov', None) is not None:
            camera_props.horizontal_fov = np.random.uniform(self.cfg['sensor']['wrist_camera']['horizontal_fov'][0], self.cfg['sensor']['wrist_camera']['horizontal_fov'][1]) if isinstance(self.cfg['sensor']['wrist_camera']['horizontal_fov'], (list, tuple)) else self.cfg['sensor']['wrist_camera']['horizontal_fov']
        camera_handle = self.gym.create_camera_sensor(env_handle, camera_props)
        local_pos = self.cfg['sensor']['wrist_camera']['position'].copy()
        wrist_cam_randomize = self.cfg['sensor']['wrist_camera'].get('rand_position', [0.01, 0.01, 0.01])
        local_pos[0] += np.random.uniform(-wrist_cam_randomize[0], wrist_cam_randomize[0])
        local_pos[1] += np.random.uniform(-wrist_cam_randomize[1], wrist_cam_randomize[1])
        local_pos[2] += np.random.uniform(-wrist_cam_randomize[2], wrist_cam_randomize[2])
        local_rot = self.cfg['sensor']['wrist_camera']['rotation'].copy()
        local_rot[2] += np.random.uniform(-0.087, 0.087)
        local_transform = gymapi.Transform()
        local_transform.p = gymapi.Vec3(*local_pos)
        local_transform.r = gymapi.Quat.from_euler_zyx(*local_rot)
        self.gym.attach_camera_to_body(camera_handle, env_handle, wrist_handle, local_transform, gymapi.FOLLOW_TRANSFORM)
        self.wrist_camera_local_pos.append(local_pos.copy())
        local_quat = local_transform.r
        self.wrist_camera_local_quat.append([local_quat.x, local_quat.y, local_quat.z, local_quat.w])
        self.wrist_camera_hfovs.append(float(camera_props.horizontal_fov))
        return camera_handle

    def _set_default_joint_angles_dict(self):
        default_joint_angles = {'FL_hip_joint': 0.2, 'FL_thigh_joint': 0.8, 'FL_calf_joint': -1.5, 'RL_hip_joint': 0.2, 'RL_thigh_joint': 0.8, 'RL_calf_joint': -1.5, 'FR_hip_joint': -0.2, 'FR_thigh_joint': 0.8, 'FR_calf_joint': -1.5, 'RR_hip_joint': -0.2, 'RR_thigh_joint': 0.8, 'RR_calf_joint': -1.5, 'z1_waist': 0.0, 'z1_shoulder': 1.48, 'z1_elbow': -1.5, 'z1_wrist_angle': 0, 'z1_forearm_roll': 0.0, 'z1_wrist_rotate': 1.57, 'z1_jointGripper': -1.57}
        return default_joint_angles

    def _create_envs(self):
        spacing = self.cfg['env']['envSpacing']
        lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        upper = gymapi.Vec3(spacing, spacing, spacing)
        num_per_row = int(np.sqrt(self.num_envs))
        asset_root = self.cfg['env']['asset']['assetRoot']
        asset_file_robot = self.cfg['env']['asset']['assetFileRobot']
        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = 3
        asset_options.collapse_fixed_joints = True
        asset_options.replace_cylinder_with_capsule = True
        asset_options.flip_visual_attachments = False
        asset_options.fix_base_link = False
        asset_options.density = 1000.0
        asset_options.angular_damping = 0.0
        asset_options.linear_damping = 0.0
        asset_options.max_angular_velocity = 1000.0
        asset_options.max_linear_velocity = 1000.0
        asset_options.armature = 0.0
        asset_options.thickness = 0.01
        asset_options.disable_gravity = False
        asset_options.use_mesh_materials = True
        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file_robot, asset_options)
        self.num_dofs_robot = self.gym.get_asset_dof_count(robot_asset)
        self.num_dofs = self.num_dofs_robot
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        self.dof_limits_lower, self.dof_limits_upper, self.torque_limits = ([], [], [])
        for i in range(self.num_dofs_robot):
            self.dof_limits_lower.append(dof_props_asset['lower'][i])
            self.dof_limits_upper.append(dof_props_asset['upper'][i])
            self.torque_limits.append(dof_props_asset['effort'][i])
        self.dof_limits_lower = to_torch(self.dof_limits_lower, device=self.device)
        self.dof_limits_upper = to_torch(self.dof_limits_upper, device=self.device)
        self.torque_limits = to_torch(self.torque_limits, device=self.device)
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)
        self.body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.body_names_to_idx = self.gym.get_asset_rigid_body_dict(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        self.dof_names_to_idx = self.gym.get_asset_dof_dict(robot_asset)
        for i in range(len(rigid_shape_props_asset)):
            rigid_shape_props_asset[i].friction = 2.0
        self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props_asset)
        default_joint_angles = self._set_default_joint_angles_dict()
        robot_dof_dict = self.gym.get_asset_dof_dict(robot_asset)
        initial_pos = np.zeros(self.num_dofs_robot, dtype=np.float32)
        for k, v in default_joint_angles.items():
            initial_pos[robot_dof_dict[k]] = v
        initial_dof_state = np.zeros(self.num_dofs_robot, dtype=gymapi.DofState.dtype)
        initial_dof_state['pos'] = initial_pos
        robot_body_dict = self.gym.get_asset_rigid_body_dict(robot_asset)
        robot_body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        feet_names = [s for s in robot_body_names if 'foot' in s]
        self.sensor_indices = []
        for name in feet_names:
            foot_idx = robot_body_dict[name]
            sensor_pose = gymapi.Transform(gymapi.Vec3(0.0, 0.0, -0.05))
            sensor_idx = self.gym.create_asset_force_sensor(robot_asset, foot_idx, sensor_pose)
            self.sensor_indices.append(sensor_idx)
        self.robot_handles = []
        self.camera_handles = []
        self.wrist_camera_local_pos = []
        self.wrist_camera_local_quat = []
        self.wrist_camera_hfovs = []
        self.envs = []
        friction_range = [0.5, 3.0]
        num_buckets = 128
        friction_buckets = torch_rand_float(friction_range[0], friction_range[1], (num_buckets, 1), device='cpu')
        for i in range(self.num_envs):
            arm_kp = 400
            gripper_kp = np.random.uniform(2, 5)
            arm_kd = 40.0
            gripper_kd = 2.5
            dof_props_asset['driveMode'][12:].fill(gymapi.DOF_MODE_POS)
            dof_props_asset['stiffness'][12:-self.num_gripper_dof].fill(arm_kp)
            dof_props_asset['damping'][12:-self.num_gripper_dof].fill(arm_kd)
            dof_props_asset['stiffness'][-self.num_gripper_dof:].fill(gripper_kp)
            dof_props_asset['damping'][-self.num_gripper_dof:].fill(gripper_kd)
            env_ptr = self.gym.create_env(self.sim, lower, upper, num_per_row)
            self.envs.append(env_ptr)
            col_group = i
            col_filter = 0
            for k in range(len(rigid_shape_props_asset)):
                rigid_shape_props_asset[k].friction = friction_buckets[np.random.randint(0, num_buckets)]
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props_asset)
            robot_start_pose = gymapi.Transform()
            robot_start_pose.p = gymapi.Vec3(-2.0, 2.0, 0.66)
            robot_start_pose.r = gymapi.Quat(0, 0, 0, 1)
            robot_handle = self.gym.create_actor(env_ptr, robot_asset, robot_start_pose, 'robot', col_group, col_filter, 0)
            self.robot_handles.append(robot_handle)
            quat_x = robot_start_pose.r.x
            quat_y = robot_start_pose.r.y
            quat_z = robot_start_pose.r.z
            quat_w = robot_start_pose.r.w
            quat_tensor = torch.tensor([quat_x, quat_y, quat_z, quat_w], device=self.device).unsqueeze(0)
            self.initial_roll_x, self.initial_pitch_y, self.initial_yaw_z = euler_from_quat(quat_tensor)
            body_props = self.gym.get_actor_rigid_body_properties(env_ptr, robot_handle)
            body_props = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_ptr, robot_handle, body_props, recomputeInertia=True)
            self.gym.set_actor_dof_properties(env_ptr, robot_handle, dof_props_asset)
            self.gym.set_actor_dof_states(env_ptr, robot_handle, initial_dof_state, gymapi.STATE_ALL)
            self._create_extra(i)
            if self.enable_camera:
                camera_handle = self._create_onboard_cameras(env_ptr, robot_handle, i)
                wrist_camera_handle = self._create_wrist_cameras(env_ptr, robot_handle, i)
                self.camera_handles.append([camera_handle, wrist_camera_handle])
        if self.enable_camera and len(self.wrist_camera_local_pos) > 0:
            self.wrist_camera_local_pos = torch.tensor(self.wrist_camera_local_pos, device=self.device, dtype=torch.float32)
            self.wrist_camera_local_quat = torch.tensor(self.wrist_camera_local_quat, device=self.device, dtype=torch.float32)
            self.wrist_camera_hfovs = torch.tensor(self.wrist_camera_hfovs, device=self.device, dtype=torch.float32)

    def _create_extra(self, env_i):
        pass

    def _load_low_level_model(self, num_priv=5 + 1 + 12, stochastic=False):
        low_level_kwargs = {'continue_from_last_std': True, 'init_std': [[0.8, 1.0, 1.0] * 4 + [1.0] * 6], 'actor_hidden_dims': [128], 'critic_hidden_dims': [128], 'activation': 'elu', 'output_tanh': False, 'leg_control_head_hidden_dims': [128, 128], 'arm_control_head_hidden_dims': [128, 128], 'priv_encoder_dims': [64, 20], 'num_leg_actions': 12, 'num_arm_actions': 6, 'adaptive_arm_gains': False, 'adaptive_arm_gains_scale': 10.0}
        num_actions = 18
        self.num_priv = num_priv
        self.num_gripper_joints = self.num_gripper_dof
        self.num_proprio = 2 + 3 + 18 + 18 + 12 + 4 + 3 + 3 + 3
        self.num_proprio += 5
        self.num_proprio += 5
        self.history_len = 10
        with torch.random.fork_rng(devices=[], enabled=False):
            low_actor_critic: ActorCritic = ActorCritic(self.num_proprio, self.num_proprio, num_actions, **low_level_kwargs, num_priv=self.num_priv, num_hist=self.history_len, num_prop=self.num_proprio)
        policy_path = self.cfg['env']['low_policy_path']
        print(f"Loading low-level pretrained policy from {policy_path} (variant={'3d_m_a2b'}, command_dim={3}, use_arm_base_message={True}, dcpc_input_dim={5}, num_proprio={self.num_proprio})...")
        loaded_dict = torch.load(policy_path, map_location=self.device)
        try:
            low_actor_critic.actor.load_state_dict({key[6:]: value for key, value in loaded_dict['model_state_dict'].items() if key.startswith('actor.')})
        except RuntimeError as exc:
            raise RuntimeError(f"Low-level checkpoint is incompatible with the configured observation layout. variant={'3d_m_a2b'}, command_dim={3}, use_arm_base_message={True}, dcpc_input_dim={5}, observe_gait_commands={True}, num_proprio={self.num_proprio}, policy_path={policy_path}") from exc
        low_actor_critic = low_actor_critic.to(self.device)
        low_actor_critic.eval()
        print('Low level pretrained policy loaded!')
        return low_actor_critic.act_inference

    def reset(self):
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(env_ids) > 0:
            self.reset_idx(env_ids)
        return super().reset()

    def reset_idx(self, env_ids=None):
        if env_ids is None:
            env_ids = to_torch(np.arange(self.num_envs), device=self.device, dtype=torch.long)
        self._reset_envs(env_ids)
        return

    def _reset_actors(self, env_ids):
        self._robot_root_states[env_ids] = self._initial_robot_root_states[env_ids]
        self._robot_root_states[env_ids, :2] += torch_rand_float(-0.0, 0.0, (len(env_ids), 2), device=self.device)
        self._robot_root_states[env_ids, 2] = 0.6
        rand_yaw_robot = torch_rand_float(-0.8, 0.8, (len(env_ids), 1), device=self.device).squeeze(1)
        if self.enable_camera:
            self._robot_root_states[env_ids, 3:7] = quat_from_euler_xyz(0 * rand_yaw_robot, 0 * rand_yaw_robot, 0.2 * rand_yaw_robot)
        else:
            self._robot_root_states[env_ids, 3:7] = quat_from_euler_xyz(0 * rand_yaw_robot, 0 * rand_yaw_robot, 0.2 * rand_yaw_robot)
        self._dof_pos[env_ids] = self._initial_dof_pos[env_ids]
        self._dof_vel[env_ids] = self._initial_dof_vel[env_ids]
        self.dof_pos_gripper[env_ids] += torch_rand_float(-0.5, 0.5, (len(env_ids), self.num_gripper_joints), device=self.device)
        self.update_roboinfo()
        rand_sign = torch.randint(0, 2, (len(env_ids),), device=self.device) * 2 - 1
        rand_magnitude = torch.rand(len(env_ids), device=self.device) * (0.15 - 0.0) + 0.0
        rand_magnitude_level02 = torch.rand(len(env_ids), device=self.device) * (0.3 - 0.15) + 0.15
        rand_magnitude_level03 = torch.rand(len(env_ids), device=self.device) * (0.212 - 0.0) + 0.0
        self.vel_line_forward_y[env_ids] = rand_sign * rand_magnitude
        self.vel_line_forward_y_level02[env_ids] = rand_sign * rand_magnitude_level02
        self.vel_line_forward_y_level03[env_ids] = rand_sign * rand_magnitude_level03
        self.vel_line_forward_x[env_ids] = torch.rand(len(env_ids), device=self.device) * (-0.212 - 0.212) + 0.212
        self.vel_angular_yaw[env_ids] = torch.rand(len(env_ids), device=self.device) * (-0.3 - 0.3) + 0.3
        self.vel_line_z[env_ids] = torch.rand(len(env_ids), device=self.device) * -0.0008 / 7 * 8 + 0.0004 / 7 * 8
        self.vel_line_z_fix[env_ids] = torch.full((len(env_ids),), 0.0002222 / 7 * 8, device=self.device)
        self.lin_circle_select[env_ids] = torch.rand(len(env_ids), device=self.device) > 0.5
        self.surpass_dist_flag[env_ids] = torch.ones(len(env_ids), device=self.device, dtype=torch.bool)

    def _reset_env_tensors(self, env_ids):
        self.progress_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0
        self._terminate_buf[env_ids] = 0
        self.num_steps_to_change_mode[env_ids] = 0
        self.increase_to_change_step[env_ids] = 1
        self.last_actions[env_ids, :] = 0
        self.last_low_actions[env_ids, :] = 0
        self.clipped_actions[env_ids, :] = 0
        self.commands[env_ids, :] = 0
        self.action_history_buf[env_ids, :, :] = 0
        self.command_history_buf[env_ids, :, :] = 0
        self.gripper_control_context[env_ids, :] = 0
        self.empty_grasp_latched[env_ids] = False
        self.curr_dist[env_ids] = 0.0
        self.closest_dist[env_ids] = -1.0
        self.reach_counter[env_ids] = 0
        self.pick_counter[env_ids] = 0

    def _refresh_sim_tensors(self):
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_force_sensor_tensor(self.sim)
        self.gym.refresh_dof_force_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_jacobian_tensors(self.sim)
        self.foot_contacts_from_sensor = self.force_sensor_tensor.norm(dim=-1) > 2.0
        self._update_base_yaw_quat()

    def _update_base_yaw_quat(self):
        base_yaw = euler_from_quat(self._robot_root_states[:, 3:7])[2]
        self.base_yaw_quat = quat_from_euler_xyz(torch.tensor(0), torch.tensor(0), base_yaw)

    def _reset_envs(self, env_ids):
        if len(env_ids) > 0:
            self.episode_counter[env_ids] += 1
            self._reset_actors(env_ids)
            self._reset_env_tensors(env_ids)
            self._refresh_sim_tensors()
            self._compute_observations(env_ids)
            if self.local_step_counter == 0:
                self.curr_ee_goal_orn_rpy[:, :] = torch.tensor([np.pi / 2, 0.0, 0.0], device=self.device)
                self.curr_ee_goal_cart[:] = torch.tensor([0.46, 0.0, 0.66], device=self.device).repeat(self.num_envs, 1)
                self.init_ee_goal_cart = self.curr_ee_goal_cart.clone()
            else:
                self.curr_ee_goal_cart[env_ids, :] = self.init_ee_goal_cart[env_ids, :]
                self.curr_ee_goal_orn_rpy[env_ids, :] = torch.tensor([np.pi / 2, 0.0, 0.0], device=self.device)
        return

    def _compute_observations(self, env_ids=None):
        if env_ids is None:
            env_ids = to_torch(np.arange(self.num_envs), device=self.device, dtype=torch.long)
        obs, cube_vel_local_xyz = self._compute_robot_obs(env_ids)
        return (obs, cube_vel_local_xyz)

    def _compute_robot_obs(self, env_ids=None):
        raise NotImplementedError

    def _get_arm_jacobian(self):
        return self.jacobian_whole[:, self.gripper_idx, :6, -(6 + self.num_gripper_dof):-self.num_gripper_dof]

    def _build_current_arm_action_chunk(self):
        arm_action_chunk = torch.zeros(self.num_envs, 1, 6, device=self.device, dtype=torch.float)
        if hasattr(self, 'ee_goal_global_cart'):
            arm_action_chunk[:, 0, :3] = self.ee_goal_global_cart - self.ee_pos
        elif hasattr(self, 'delta_goal_cart'):
            arm_action_chunk[:, 0, :3] = self.delta_goal_cart
        if hasattr(self, 'delta_goal_orn'):
            arm_action_chunk[:, 0, 3:] = self.delta_goal_orn
        return arm_action_chunk

    def _update_marl_messages(self):
        arm_action_chunk = self._build_current_arm_action_chunk()
        message = compute_m_a2b(arm_action_chunk, self._get_arm_jacobian())
        self.m_a2b[:] = message

    def _compute_low_level_observations(self):
        self._step_contact_targets()
        self._update_marl_messages()
        base_ang_vel = quat_rotate_inverse(self._robot_root_states[:, 3:7], self._robot_root_states[:, 10:13])
        commands = self.commands.clone()
        low_level_obs_buf = torch.cat((self.get_body_orientation(), base_ang_vel, reindex_all(self._dof_pos - self._initial_dof_pos)[:, :-self.num_gripper_joints], reindex_all(self._dof_vel * 0.05)[:, :-self.num_gripper_joints], reindex_all(self.last_low_actions)[:, :12], reindex_feet(self.foot_contacts_from_sensor), commands[:, :3], self.curr_ee_goal_cart, 0 * self.curr_ee_goal_cart), dim=-1)
        low_level_obs_buf = torch.cat((low_level_obs_buf, self.m_a2b), dim=-1)
        low_level_obs_buf = torch.cat((low_level_obs_buf, self.gait_indices.unsqueeze(1), self.clock_inputs), dim=-1)
        self.low_obs_history_buf = torch.where((self.progress_buf < 1)[:, None, None], torch.stack([low_level_obs_buf] * 10, dim=1), self.low_obs_history_buf)
        self.low_obs_buf = torch.cat([low_level_obs_buf, self.low_obs_history_buf.view(self.num_envs, -1)], dim=-1)
        self.low_obs_history_buf = torch.cat([self.low_obs_history_buf[:, 1:], low_level_obs_buf.unsqueeze(1)], dim=1)

    def get_body_orientation(self, return_yaw=False):
        r, p, y = euler_from_quat(self._robot_root_states[:, 3:7])
        body_angles = torch.stack([r, p, y], dim=-1)
        if not return_yaw:
            return body_angles[:, :-1]
        else:
            return body_angles

    def get_ee_goal_spherical_center(self):
        center = torch.cat([self._robot_root_states[:, :2], torch.zeros(self.num_envs, 1, device=self.device)], dim=1)
        center = center + quat_apply(self.base_yaw_quat, self.ee_goal_center_offset)
        return center

    def _compute_torques(self, actions):
        actions_scaled = actions * self.motor_strength * self.low_action_scale
        default_torques = self.p_gains * (actions_scaled + self.default_dof_pos_wo_gripper - self.dof_pos_wo_gripper) - self.d_gains * self.dof_vel_wo_gripper
        default_torques[:, -6:] = 0
        torques = torch.cat([default_torques, self.gripper_torques_zero], dim=-1)
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def control_ik(self, dpose):
        j_eef_T = torch.transpose(self.ee_j_eef, 1, 2)
        lmbda = torch.eye(6, device=self.device) * 0.05 ** 2
        A = torch.bmm(self.ee_j_eef, j_eef_T) + lmbda[None, ...]
        u = torch.bmm(j_eef_T, torch.linalg.solve(A, dpose))
        return u.squeeze(-1)

    def _get_seg_id(self):
        return 2

    def _get_camera_obs(self):
        seg_id = self._get_seg_id()
        seg_image = torch.stack(self.camera_sensor_dict['forward_seg']).to(self.device)
        forward_mask = seg_image == seg_id
        wrist_seg_image = torch.stack(self.camera_sensor_dict['wrist_seg']).to(self.device)
        wrist_mask = wrist_seg_image == seg_id
        wrist_mask_image = wrist_mask.float()
        forward_mask_image = forward_mask.float()
        wrist_mask_image[wrist_mask_image > 0.5] = 1.0
        wrist_mask_image[wrist_mask_image <= 0.5] = 0.0
        forward_mask_image[forward_mask_image > 0.5] = 1.0
        forward_mask_image[forward_mask_image <= 0.5] = 0.0
        forward_color_img = torch.stack(self.camera_sensor_dict['forward_color']).to(self.device)
        wirst_color_img = torch.stack(self.camera_sensor_dict['wirst_color']).to(self.device)
        forward_color_img_3ch = forward_color_img[..., :3]
        wirst_color_img_3ch = wirst_color_img[..., :3]
        normalized_forward_color_img = (forward_color_img_3ch - 0.0) / (255.0 - 0.0)
        normalized_wirst_color_img = (wirst_color_img_3ch - 0.0) / (255.0 - 0.0)
        depth_image = torch.stack(self.camera_sensor_dict['forward_depth']).to(self.device)
        depth_image[depth_image < -3] = -3
        depth_image[depth_image > -self.depth_clip_lower] = 0
        depth_image *= -1
        normalized_depth = (depth_image - 0.0) / (3.0 - 0.0)
        wirst_depth_image = torch.stack(self.camera_sensor_dict['wrist_depth']).to(self.device)
        wirst_depth_image[wirst_depth_image < -3] = -3
        wirst_depth_image[wirst_depth_image > -self.depth_clip_lower] = 0
        wirst_depth_image *= -1
        normalized_wrist_depth = (wirst_depth_image - 0.0) / (3.0 - 0.0)
        forward_seg_depth = normalized_depth * forward_mask_image
        wrist_seg_depth = normalized_wrist_depth * wrist_mask_image
        if self.cfg['sensor']['wrist_camera'].get('resized_resolution', False):
            cprint(f'wrist_camera resized_resolution is True', 'yellow')
            wrist_mask_image = self.resize_transform(wrist_mask_image)
            wrist_seg_depth = self.resize_transform(wrist_seg_depth)
        self.nor_forward_color_flatten = normalized_forward_color_img.flatten(start_dim=1)
        self.nor_wirst_color_flatten = normalized_wirst_color_img.flatten(start_dim=1)
        self.nor_forward_depth_flatten = normalized_depth.flatten(start_dim=1)
        self.nor_wirst_depth_flatten = normalized_wrist_depth.flatten(start_dim=1)
        self.cat_two_camera_RGBD_flatten_tensor = torch.cat((self.nor_forward_color_flatten, self.nor_wirst_color_flatten, self.nor_forward_depth_flatten, self.nor_wirst_depth_flatten), dim=1)
        self.cat_forward_camera_RGBD_flatten_tensor = torch.cat((self.nor_forward_color_flatten, self.nor_forward_depth_flatten), dim=1)
        self.cfg['env']['cat_two_camera_RGBD_flatten_tensor'] = self.cat_two_camera_RGBD_flatten_tensor
        self.cfg['env']['cat_forward_camera_RGBD_flatten_tensor'] = self.cat_forward_camera_RGBD_flatten_tensor
        return (normalized_depth.flatten(start_dim=1), normalized_wrist_depth.flatten(start_dim=1), forward_mask_image.flatten(start_dim=1), wrist_mask_image.flatten(start_dim=1), forward_seg_depth.flatten(start_dim=1), wrist_seg_depth.flatten(start_dim=1))

    def check_termination(self):
        base_quat = self._robot_root_states[:, 3:7]
        r, p, _ = euler_from_quat(base_quat)
        z = self._robot_root_states[:, 2]
        r_term = torch.abs(r) > 0.8
        p_term = torch.abs(p) > 0.8
        z_term = z < 0.1
        self.timeout_buf = self.progress_buf >= self.max_episode_length
        curr_ee_pos_local = quat_rotate_inverse(self._robot_root_states[:, 3:7], self.ee_pos - self.arm_base)
        ik_fail = (self.curr_ee_goal_cart[:, -1:] - curr_ee_pos_local[:, -1:]).norm(dim=-1) > 0.2
        self.reset_buf[:] = self.timeout_buf | r_term | p_term | z_term | ik_fail

    def get_walking_cmd_mask(self, env_ids=None, return_all=False):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        walking_mask0 = torch.abs(self.commands[env_ids, 0]) > LIN_VEL_X_CLIP
        walking_mask1 = torch.abs(self.commands[env_ids, 1]) > ANG_VEL_PITCH_CLIP
        walking_mask2 = torch.abs(self.commands[env_ids, 2]) > ANG_VEL_YAW_CLIP
        walking_mask = walking_mask0 | walking_mask1 | walking_mask2
        if return_all:
            return (walking_mask0, walking_mask1, walking_mask2, walking_mask)
        return walking_mask

    def _step_contact_targets(self):
        frequencies = 2
        phases = 0.5
        offsets = 0
        bounds = 0
        durations = 0.5
        self.gait_indices = torch.remainder(self.gait_indices + self.dt * frequencies, 1.0)
        is_walking = self.get_walking_cmd_mask()
        suddenstop_indices = ((self.gait_wait_timer > 0) | ~is_walking & self.is_walking).bool()
        if len(self.gait_indices[suddenstop_indices]) > 0:
            self.gait_indices[suddenstop_indices] += 1
        overdue_indices = self.gait_wait_timer >= GAIT_WAIT_TIME
        if len(self.gait_indices[overdue_indices]) > 0:
            self.gait_indices[overdue_indices] = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            self.gait_wait_timer[overdue_indices] = 0
        elseindices = (self.gait_wait_timer == 0) & (~is_walking & ~self.is_walking)
        elseindices = elseindices.to(torch.bool)
        if len(self.gait_indices[elseindices]) > 0:
            self.gait_wait_timer[elseindices] = 0
            self.gait_indices[elseindices] = 0
        self.is_walking = is_walking
        foot_indices = [self.gait_indices + phases + offsets + bounds, self.gait_indices + offsets, self.gait_indices + bounds, self.gait_indices + phases]
        self.clock_inputs[:, 0] = torch.sin(2 * np.pi * foot_indices[0])
        self.clock_inputs[:, 1] = torch.sin(2 * np.pi * foot_indices[1])
        self.clock_inputs[:, 2] = torch.sin(2 * np.pi * foot_indices[2])
        self.clock_inputs[:, 3] = torch.sin(2 * np.pi * foot_indices[3])

    def get_all_pos_targets(self, ee_goal_cart, ee_goal_orn_quat):
        dpos = ee_goal_cart - self.ee_pos
        drot = orientation_error(ee_goal_orn_quat, self.ee_orn / torch.norm(self.ee_orn, dim=-1).unsqueeze(-1))
        dpose = torch.cat([dpos, drot], dim=-1).unsqueeze(-1)
        arm_pos_targets = self.control_ik(dpose) + self._dof_pos[:, -(6 + self.num_gripper_joints):-self.num_gripper_joints]
        all_pos_targets = torch.zeros_like(self._dof_pos)
        all_pos_targets[:, -(6 + self.num_gripper_joints):-self.num_gripper_joints] = arm_pos_targets
        all_pos_targets[:, -self.num_gripper_joints:] = self.gripper_dof_pos
        return all_pos_targets

    def get_torques(self):
        self.torques = self._compute_torques(self.last_low_actions)
        return self.torques

    def compute_table_command_level_01(self):
        self.num_steps_to_change_mode[...] += 1
        mask_step_change = self.num_steps_to_change_mode % (self.rand_change_step * 6 * self.increase_to_change_step) == 0
        self.increase_to_change_step[mask_step_change] += 1
        true_count = mask_step_change.sum().item()
        self.rand_change_step[mask_step_change] = torch.randint(low=40, high=60, size=(true_count,), device=self.device)
        self.table_commands[:, 0] = 0
        self.table_commands[:, 1] = self.vel_line_forward_y
        self.table_commands[self.lin_circle_select, 5] = self.vel_angular_yaw[self.lin_circle_select]
        self.table_commands[~self.lin_circle_select, 5] = 0
        self.table_commands[:, 2] = 0

    def compute_table_command_level_02(self):
        self.num_steps_to_change_mode[...] += 1
        mask_step_change = self.num_steps_to_change_mode % (self.rand_change_step * 6 * self.increase_to_change_step) == 0
        self.increase_to_change_step[mask_step_change] += 1
        true_count = mask_step_change.sum().item()
        self.rand_change_step[mask_step_change] = torch.randint(low=40, high=60, size=(true_count,), device=self.device)
        self.table_commands[:, 0] = 0
        self.table_commands[:, 1] = self.vel_line_forward_y_level02
        self.table_commands[self.lin_circle_select, 5] = self.vel_angular_yaw[self.lin_circle_select]
        self.table_commands[~self.lin_circle_select, 5] = 0
        self.table_commands[:, 2] = 0

    def compute_table_command_level_03(self):
        self.num_steps_to_change_mode[...] += 1
        mask_step_change = self.num_steps_to_change_mode % (self.rand_change_step * 6 * self.increase_to_change_step) == 0
        self.increase_to_change_step[mask_step_change] += 1
        true_count = mask_step_change.sum().item()
        self.rand_change_step[mask_step_change] = torch.randint(low=40, high=60, size=(true_count,), device=self.device)
        self.vel_line_forward_y_level03[mask_step_change] = torch.rand(true_count, device=self.device) * (-0.212 - 0.212) + 0.212
        self.vel_line_forward_x[mask_step_change] = torch.rand(true_count, device=self.device) * (-0.212 - 0.212) + 0.212
        self.vel_angular_yaw[mask_step_change] = torch.rand(true_count, device=self.device) * (-0.3 - 0.3) + 0.3
        self.vel_line_z[mask_step_change] = torch.rand(true_count, device=self.device) * -0.0008 / 7 * 8 + 0.0004 / 7 * 8
        self.table_commands[:, 0] = self.vel_line_forward_x
        self.table_commands[:, 1] = self.vel_line_forward_y_level03
        self.table_commands[:, 5] = self.vel_angular_yaw
        self.table_commands[:, 2] = 0

    def compute_table_command_level_04(self):
        self.num_steps_to_change_mode[...] += 1
        mask_step_change = self.num_steps_to_change_mode % (self.rand_change_step * 6 * self.increase_to_change_step) == 0
        self.increase_to_change_step[mask_step_change] += 1
        true_count = mask_step_change.sum().item()
        self.rand_change_step[mask_step_change] = torch.randint(low=40, high=60, size=(true_count,), device=self.device)
        self.vel_line_forward_y_level03[mask_step_change] = torch.rand(true_count, device=self.device) * (-0.2 - 0.2) + 0.2
        self.vel_line_forward_x[mask_step_change] = torch.rand(true_count, device=self.device) * (-0.2 - 0.2) + 0.2
        self.vel_angular_yaw[mask_step_change] = torch.rand(true_count, device=self.device) * (-0.3 - 0.3) + 0.3
        self.vel_line_z[mask_step_change] = torch.rand(true_count, device=self.device) * -0.0008 / 7 * 8 + 0.0004 / 7 * 8
        self.table_commands[:, 0] = self.vel_line_forward_x
        self.table_commands[:, 1] = self.vel_line_forward_y_level03
        self.table_commands[:, 5] = self.vel_angular_yaw
        self.table_commands[:, 2] = self.vel_line_z

    def floating_table_control(self):
        if self.table_level == 'Level01':
            self.compute_table_command_level_01()
        elif self.table_level == 'Level02':
            self.compute_table_command_level_02()
        elif self.table_level == 'Level03':
            self.compute_table_command_level_03()
        elif self.table_level == 'Level04':
            self.compute_table_command_level_04()
        elif self.table_level == 'Level05':
            self.compute_table_command_level_05()
        elif self.table_level == 'Level00':
            self.compute_table_command_level_00()
        else:
            raise ValueError(f'table_level {self.table_level} is not supported')
        actor_root_state_copy = self._root_states.clone()
        table_root_pos = self._root_states[self._table_actor_ids, :2]
        table_root_quat = self._root_states[self._table_actor_ids, 3:7]
        v_local = torch.zeros((self.num_envs, 3), device=self._root_states.device, dtype=self._root_states.dtype)
        v_local[:, 0] = self.table_commands[:, 0]
        v_local[:, 1] = self.table_commands[:, 1]
        v_global = quat_rotate(table_root_quat, v_local)
        actor_root_state_copy[self._table_actor_ids, 7] = v_global[:, 0]
        actor_root_state_copy[self._table_actor_ids, 8] = v_global[:, 1]
        actor_root_state_copy[self._table_actor_ids, 9] = 0
        self.table_commands[:, 4] = self.table_commands[:, 4] + self.table_commands[:, 2]
        self.table_commands[:, 4] = torch.clamp(self.table_commands[:, 4], max=self.table_z_upper - self.table_dimz / 2.0, min=self.table_z_lower - self.table_dimz / 2.0)
        self.table_heights = self.table_commands[:, 4] + self.table_dimz / 2.0
        actor_root_state_copy[self._table_actor_ids, 2] = self.table_commands[:, 4]
        actor_root_state_copy[self._table_actor_ids, 12] = self.table_commands[:, 5]
        actor_root_state_copy[self._table_actor_ids, 3:5] = 0.0
        actor_root_state_copy[self._table_actor_ids, 10:12] = 0.0
        _table_actor_ids32 = self._table_actor_ids.to(torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(actor_root_state_copy), gymtorch.unwrap_tensor(_table_actor_ids32), self.num_envs)

    def step(self, actions: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, Dict[str, Any]]:
        if self.rand_control:
            self.control_freq_low = random.randint(self.control_freq_low_init - 1, self.control_freq_low_init)
        if self.dr_randomizations.get('actions', None):
            actions = self.dr_randomizations['actions']['noise_lambda'](actions)
        action_tensor = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        ee_goal_cart, ee_goal_orn_quat = self.pre_physics_step(action_tensor)
        evaluation_target_override = None
        if evaluation_target_override is not None:
            ee_goal_cart, ee_goal_orn_quat = evaluation_target_override(self, ee_goal_cart, ee_goal_orn_quat)
        img_delay_frame = self.img_delay_frame
        if self.img_delay_frame >= 1:
            img_delay_frame = random.randint(self.img_delay_frame - 1, self.img_delay_frame)
        time1 = time.time()
        for low_step in range(self.control_freq_low):
            self._compute_low_level_observations()
            with torch.no_grad():
                low_actions = self.low_level_policy(self.low_obs_buf.detach(), hist_encoding=True)
            low_actions = reindex_all(low_actions)
            self.last_low_actions[:] = low_actions[:]
            for i in range(self.control_freq_inv):
                env_torques = self.get_torques()
                all_pos_targets = self.get_all_pos_targets(ee_goal_cart, ee_goal_orn_quat)
                self.floating_table_control()
                self.table_heights = self.table_commands[:, 4] + self.table_dimz / 2.0
                self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(all_pos_targets))
                self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(env_torques))
                self.gym.simulate(self.sim)
                self._refresh_sim_tensors()
            evaluation_step_callback = None
            if evaluation_step_callback is not None:
                evaluation_step_callback(self)
            if self.enable_camera:
                if self.control_freq_low - low_step - 1 == img_delay_frame:
                    self.obtain_imgs()
        self.one_epoch_step += 1
        if self.device == 'cpu':
            self.gym.fetch_results(self.sim, True)
        self.post_physics_step()
        self.timeout_buf = (self.progress_buf >= self.max_episode_length - 1) & (self.reset_buf != 0)
        if self.dr_randomizations.get('observations', None):
            self.obs_buf = self.dr_randomizations['observations']['noise_lambda'](self.obs_buf)
        self.extras['time_outs'] = self.timeout_buf.to(self.rl_device)
        self.obs_dict['obs'] = torch.clamp(self.obs_buf, -self.clip_obs, self.clip_obs).to(self.rl_device)
        if self.num_states > 0:
            self.obs_dict['states'] = self.get_state()
        return (self.obs_dict, self.rew_buf.to(self.rl_device), self.reset_buf.to(self.rl_device), self.extras)

    def pre_physics_step(self, action_tensor):
        action_delay = 0
        self.action_history_buf = torch.cat([self.action_history_buf[:, 1:], action_tensor[:, None, :]], dim=1)
        action_tensor = self.action_history_buf[:, -action_delay - 1]
        self.actions[:] = action_tensor[:]
        self.delta_goal_cart = torch.clip(self.actions[:, :3], -0.02, 0.02)
        self.curr_ee_goal_cart[:] = self.curr_ee_goal_cart + self.delta_goal_cart
        self.curr_ee_goal_cart[:, 0] = torch.clip(self.curr_ee_goal_cart[:, 0], 0.0, 0.7)
        self.curr_ee_goal_cart[:, 1] = torch.clip(self.curr_ee_goal_cart[:, 1], -0.7, 0.7)
        self.curr_ee_goal_cart[:, 2] = torch.clip(self.curr_ee_goal_cart[:, 2], -0.6, 0.6)
        ee_goal_cart = quat_apply(self._robot_root_states[:, 3:7], self.curr_ee_goal_cart) + self.arm_base
        self.ee_goal_global_cart = ee_goal_cart.clone()
        self.delta_goal_orn = torch.clip(self.actions[:, 3:6], -0.06, 0.06)
        self.curr_ee_goal_orn_rpy[:] = self.curr_ee_goal_orn_rpy + self.delta_goal_orn
        ee_goal_local_orn = quat_from_euler_xyz(self.curr_ee_goal_orn_rpy[:, 0], self.curr_ee_goal_orn_rpy[:, 1], self.curr_ee_goal_orn_rpy[:, 2])
        ee_goal_orn_quat = quat_mul(self._robot_root_states[:, 3:7], ee_goal_local_orn)
        self.ee_goal_global_orn_quat = ee_goal_orn_quat.clone()
        self._update_marl_messages()
        self.set_gripper()
        self.clip_commands()
        self.commands[:, 1] = 0
        self.commands[:, 2] = torch.clip(self.actions[:, 8], -0.6, 0.6)
        if self.cfg['env'].get('smallValueSetZero', False):
            moving_mask = torch.logical_or(torch.abs(self.commands[:, 0]) > LIN_VEL_X_CLIP, torch.abs(self.commands[:, 2]) > ANG_VEL_YAW_CLIP)
            self.commands[:, :] *= moving_mask.unsqueeze(1)
        self.clipped_actions[:, :3] = self.delta_goal_cart[:].clone()
        self.clipped_actions[:, 3:6] = self.delta_goal_orn[:].clone()
        self.clipped_actions[:, 6] = self.actions[:, 6].clone()
        self.clipped_actions[:, 7] = self.commands[:, 0].clone()
        self.clipped_actions[:, 8] = self.commands[:, 2].clone()
        self.command_history_buf = torch.cat([self.command_history_buf[:, 1:], self.clipped_actions[:, None, :]], dim=1)
        return (ee_goal_cart, ee_goal_orn_quat)

    def set_gripper(self):
        u_gripper = self.actions[:, 6].unsqueeze(-1)
        if self.num_gripper_dof == 1:
            self.gripper_dof_pos[:] = torch.where(u_gripper >= 0, self.dof_limits_lower[-1].item(), self.dof_limits_upper[-1].item())
        elif self.num_gripper_dof == 2:
            self.gripper_dof_pos[:, -2] = torch.where(u_gripper >= 0, self.dof_limits_lower[-2].item(), self.dof_limits_upper[-2].item())
            self.gripper_dof_pos[:, -1] = torch.where(u_gripper >= 0, self.dof_limits_lower[-1].item(), self.dof_limits_upper[-1].item())
        else:
            raise NotImplementedError

    def clip_commands(self):
        self.commands[:, 0] = torch.clip(self.actions[:, 7], -0.45, 0.45)

    def _compute_states_buf(self):
        self.states_buf[:] = torch.cat([self.camera_history_buf.view(self.num_envs, -1), self.obs_buf[:, self.num_features + 6:-(self.num_actions + 3 + 180 + 2)], self.obs_buf[:, -self.num_actions:]], dim=-1)

    def update_roboinfo(self):
        base_quat = self._robot_root_states[:, 3:7]
        arm_base_local = torch.tensor([0.3, 0.0, 0.09], device=self.device).repeat(self.num_envs, 1)
        self.arm_base = quat_apply(base_quat, arm_base_local) + self._robot_root_states[:, :3]

    def obtain_imgs(self):
        self.gym.fetch_results(self.sim, True)
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        self.gym.start_access_image_tensors(self.sim)
        self.depth_image_flat, self.wrist_depth_image_flat, self.forward_mask, self.wrist_mask, self.forward_depth_seg, self.wrist_depth_seg = self._get_camera_obs()
        self.gym.end_access_image_tensors(self.sim)

    def make_img_obs(self):
        tensor_obs = torch.cat([self.forward_mask, self.wrist_mask, self.forward_depth_seg, self.wrist_depth_seg], dim=-1)
        self.camera_history_buf = torch.where((self.progress_buf <= 1)[:, None, None], torch.stack([tensor_obs] * self.camera_history_len, dim=1), self.camera_history_buf)
        self.camera_history_buf = torch.cat([self.camera_history_buf[:, 1:], tensor_obs.unsqueeze(1)], dim=1)

    def post_physics_step(self):
        self.progress_buf += 1
        self.global_step_counter += 1
        self.local_step_counter += 1
        self._refresh_sim_tensors()
        self.update_roboinfo()
        self.check_termination()
        self.compute_reward()
        self.last_actions[:] = self.actions[:]
        self._compute_observations()
        if self.enable_camera:
            self.make_img_obs()
            self._compute_states_buf()
        self.extras['terminate'] = self._terminate_buf.to(self.rl_device)
        return

    def compute_reward(self):
        self.closest_dist = torch.minimum(self.closest_dist, self.curr_dist)
        self.highest_object = torch.maximum(self.highest_object, self.curr_height)
        self.success_counter[self.lifted_object & (self.pick_counter < 1)] += 1
        self.pick_counter = torch.where(self.lifted_object, self.pick_counter + 1, torch.zeros_like(self.pick_counter))
        self.reset_buf = torch.where(self.pick_counter >= self.hold_steps, torch.ones_like(self.reset_buf), self.reset_buf)

@torch.jit.script
def reindex_all(vec: Tensor) -> Tensor:
    return torch.hstack((vec[:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]], vec[:, 12:]))

@torch.jit.script
def reindex_feet(vec):
    return vec[:, [1, 0, 3, 2]]

class B1Z1PickMulti(B1Z1Base, PredictPoint):

    def __init__(self, cfg_terrain=None, table_height=None, camera_6p_tensor=None, grasp_cv_tensor=None, cube_init_tensor=None, eval=False, *args, **kwargs):
        self.cfg_terrain = cfg_terrain
        self.num_actors = 3
        cprint(f'B1Z1PickMulti is called', 'cyan')
        B1Z1Base.__init__(self, *args, **kwargs)
        PredictPoint.__init__(self, camera_6p_tensor, grasp_cv_tensor, cube_init_tensor, device=self.device)
        self.obj_move_prob = self.cfg['env'].get('obj_move_prob', 0.0)

    def update_roboinfo(self):
        super().update_roboinfo()
        base_obj_dis = self._cube_root_states[:, :2] - self.arm_base[:, :2]

    def _setup_obs_and_action_info(self):
        super()._setup_obs_and_action_info(removed_dim=9 + 30 * 6 + 2, num_action=9, num_obs=38 + 30 * 6 + 2 + self.num_features - 1)

    def _extra_env_settings(self):
        self.multi_obj = self.cfg['env']['asset']['asset_multi']
        self.obj_list = list(self.multi_obj.keys())
        self.obj_height = [self.multi_obj[obj]['height'] for obj in self.obj_list]
        self.obj_orn = [self.multi_obj[obj]['orientation'] for obj in self.obj_list]
        obj_dir = os.path.join(self.cfg['env']['asset']['assetRoot'], self.cfg['env']['asset']['assetFileObj'])
        self.features = np.load(os.path.join(self.cfg['env']['asset']['assetRoot'], 'features.npy'))
        self.num_features = self.features.shape[1]

    def _init_tensors(self):
        super()._init_tensors()
        self._table_root_states = self._root_states.view(self.num_envs, self.num_actors, self._actor_root_state.shape[-1])[..., 1, :]
        self._initial_table_root_states = self._table_root_states.clone()
        self._initial_table_root_states[:, 7:13] = 0.0
        self._cube_root_states = self._root_states.view(self.num_envs, self.num_actors, self._actor_root_state.shape[-1])[..., 2, :]
        self._initial_cube_root_states = self._cube_root_states.clone()
        self._initial_cube_root_states[:, 7:13] = 0.0
        self._table_actor_ids = self.num_actors * torch.arange(self.num_envs, device=self.device, dtype=torch.long) + 1
        self._cube_actor_ids = self.num_actors * torch.arange(self.num_envs, device=self.device, dtype=torch.long) + 2
        self.table_idx = self.gym.find_actor_rigid_body_index(self.envs[0], self.table_handles[0], 'box', gymapi.DOMAIN_ENV)
        self.lifted_success_threshold = self.cfg['env']['liftedSuccessThreshold']
        self.lifted_object = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.highest_object = -torch.ones(self.num_envs, device=self.device, dtype=torch.float)
        self.curr_height = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        self.lifted_now = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

    def _create_extra(self, env_i):
        self.env_ptr = self.envs[env_i]
        col_group = env_i
        col_filter = 0
        i = env_i
        obj_idx = i % len(self.obj_list)
        obj_asset = self.ycb_asset_list[obj_idx]
        obj_height = self.obj_height[obj_idx]
        table_pos = [0.0, 2.0, self.table_dims.z / 2]
        self.table_heights[i] = table_pos[-1] + self.table_dims.z / 2
        table_start_pose = gymapi.Transform()
        table_start_pose.p = gymapi.Vec3(*table_pos)
        table_start_pose.r = gymapi.Quat(0, 0, 0, 1)
        self.table_start_pose = table_start_pose
        self.table_handle = self.gym.create_actor(self.env_ptr, self.table_asset, table_start_pose, 'table', col_group, col_filter, 1)
        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(0.0, 2.0, 0.5)
        pose.r = gymapi.Quat(0, 0, 0.7071, -0.7071)
        self.cube_start_pose = gymapi.Transform()
        self.cube_start_pose.p.x = table_start_pose.p.x
        self.cube_start_pose.p.y = table_start_pose.p.y
        self.cube_start_pose.p.z = self.table_heights[i] + obj_height
        self.cube_handle = self.gym.create_actor(self.env_ptr, obj_asset, self.cube_start_pose, 'cube', col_group, col_filter, 2)
        self.cube_indices[i] = self.gym.get_actor_index(self.env_ptr, self.cube_handle, gymapi.DOMAIN_SIM)
        self.cube_handles.append(self.cube_handle)
        self.table_handles.append(self.table_handle)
        self.feature_obs[i, :] = self.features[obj_idx, :]
        self.init_height[i] = obj_height
        self.init_quat[i, :] = torch.tensor(self.obj_orn[obj_idx], device=self.device)

    def _create_envs(self):
        asset_root = self.cfg['env']['asset']['assetRoot']
        asset_file_ycb = self.cfg['env']['asset']['assetFileObj']
        self.table_heights = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        self.table_dimz = 0.1
        self.table_dims = gymapi.Vec3(0.2, 0.2, self.table_dimz)
        table_options = gymapi.AssetOptions()
        table_options.fix_base_link = False
        table_options.density = 50000
        self.table_asset = self.gym.create_box(self.sim, self.table_dims.x, self.table_dims.y, self.table_dims.z, table_options)
        table_rigid_shape_props = self.gym.get_asset_rigid_shape_properties(self.table_asset)
        table_rigid_shape_props[0].friction = 2.0
        self.gym.set_asset_rigid_shape_properties(self.table_asset, table_rigid_shape_props)
        ycb_opts = gymapi.AssetOptions()
        ycb_opts.use_mesh_materials = True
        ycb_opts.vhacd_enabled = True
        ycb_opts.override_inertia = True
        ycb_opts.override_com = False
        ycb_opts.mesh_normal_mode = gymapi.COMPUTE_PER_VERTEX
        ycb_opts.disable_gravity = False
        ycb_opts.fix_base_link = False
        self.ycb_asset_list = []
        cprint(f'############## len(self.obj_list) is {len(self.obj_list)} ################', 'yellow')
        for i in range(len(self.obj_list)):
            file_path = asset_file_ycb + self.obj_list[i] + '/model.urdf'
            ycb_asset = self.gym.load_asset(self.sim, asset_root, file_path, ycb_opts)
            ycb_asset_props = self.gym.get_asset_rigid_shape_properties(ycb_asset)
            for i in range(len(ycb_asset_props)):
                ycb_asset_props[i].friction = 2.0
            self.gym.set_asset_rigid_shape_properties(ycb_asset, ycb_asset_props)
            self.ycb_asset_list.append(ycb_asset)
        self.table_handles, self.cube_handles = ([], [])
        self.cube_indices = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self.feature_obs = torch.zeros(self.num_envs, self.num_features, device=self.device, dtype=torch.float)
        self.features = torch.tensor(self.features, device=self.device, dtype=torch.float)
        self.init_height = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        self.init_quat = torch.zeros(self.num_envs, 4, device=self.device, dtype=torch.float)
        super()._create_envs()

    def _reset_envs(self, env_ids):
        super()._reset_envs(env_ids)
        if len(env_ids) > 0:
            num_group = self.num_envs // 30
            bowl_indices_np = np.array([[0 + i * 30, 9 + i * 30, 8 + i * 30, 23 + i * 30, 27 + i * 30] for i in range(num_group)]).reshape(1, -1).squeeze()
            bowl_indices = torch.from_numpy(bowl_indices_np).to(self.device)
            ball_indices_np = np.array([[3 + i * 30, 14 + i * 30, 15 + i * 30, 19 + i * 30] for i in range(num_group)]).reshape(1, -1).squeeze()
            ball_indices = torch.from_numpy(ball_indices_np).to(self.device)
            long_box_indices_np = np.array([[1 + i * 30] for i in range(num_group)]).reshape(1, -1).squeeze()
            long_box_indices = torch.from_numpy(long_box_indices_np).to(self.device)
            square_box_indices_np = np.array([[11 + i * 30, 20 + i * 30] for i in range(num_group)]).reshape(1, -1).squeeze()
            square_box_indices = torch.from_numpy(square_box_indices_np).to(self.device)
            bottle_indices_np = np.array([[2 + i * 30, 6 + i * 30, 18 + i * 30, 21 + i * 30, 26 + i * 30, 29 + i * 30] for i in range(num_group)]).reshape(1, -1).squeeze()
            bottle_indices = torch.from_numpy(bottle_indices_np).to(self.device)
            cup_indices_np = np.array([[5 + i * 30, 12 + i * 30, 24 + i * 30, 25 + i * 30] for i in range(num_group)]).reshape(1, -1).squeeze()
            cup_indices = torch.from_numpy(cup_indices_np).to(self.device)
            drill_indices_np = np.array([[7 + i * 30] for i in range(num_group)]).reshape(1, -1).squeeze()
            drill_indices = torch.from_numpy(drill_indices_np).to(self.device)
            lipton_tea_indices_np = np.array([[7 + i * 30] for i in range(num_group)]).reshape(1, -1).squeeze()
            lipton_tea_indices = torch.from_numpy(lipton_tea_indices_np).to(self.device)
            plate_holder_indices_np = np.array([[16 + i * 30] for i in range(num_group)]).reshape(1, -1).squeeze()
            plate_holder_tea_indices = torch.from_numpy(plate_holder_indices_np).to(self.device)
            book_holder_3_indices_np = np.array([[17 + i * 30] for i in range(num_group)]).reshape(1, -1).squeeze()
            book_holder_3_tea_indices = torch.from_numpy(book_holder_3_indices_np).to(self.device)
            phillips_screwdriver_indices_np = np.array([[22 + i * 30] for i in range(num_group)]).reshape(1, -1).squeeze()
            phillips_screwdriver_tea_indices = torch.from_numpy(phillips_screwdriver_indices_np).to(self.device)
            Plastic_banana_indices_np = np.array([[2 + i * 30] for i in range(num_group)]).reshape(1, -1).squeeze()
            Plastic_banana_tea_indices = torch.from_numpy(Plastic_banana_indices_np).to(self.device)
            clear_box_indices_np = np.array([[28 + i * 30] for i in range(num_group)]).reshape(1, -1).squeeze()
            clear_box_tea_indices = torch.from_numpy(clear_box_indices_np).to(self.device)
            bowl_indices = bowl_indices.long()
            ball_indices = ball_indices.long()
            long_box_indices = long_box_indices.long()
            square_box_indices = square_box_indices.long()
            bottle_indices = bottle_indices.long()
            cup_indices = cup_indices.long()
            drill_indices = drill_indices.long()
            lipton_tea_indices = lipton_tea_indices.long()
            plate_holder_tea_indices = plate_holder_tea_indices.long()
            book_holder_3_tea_indices = book_holder_3_tea_indices.long()
            phillips_screwdriver_tea_indices = phillips_screwdriver_tea_indices.long()
            Plastic_banana_tea_indices = Plastic_banana_tea_indices.long()
            clear_box_tea_indices = clear_box_tea_indices.long()
            bowl_success_time = (self.success_counter[bowl_indices].sum().item(), self.episode_counter[bowl_indices].sum().item())
            ball_success_time = (self.success_counter[ball_indices].sum().item(), self.episode_counter[ball_indices].sum().item())
            longbox_success_time = (self.success_counter[long_box_indices].sum().item(), self.episode_counter[long_box_indices].sum().item())
            squarebox_success_time = (self.success_counter[square_box_indices].sum().item(), self.episode_counter[square_box_indices].sum().item())
            bottle_success_time = (self.success_counter[bottle_indices].sum().item(), self.episode_counter[bottle_indices].sum().item())
            cup_success_time = (self.success_counter[cup_indices].sum().item(), self.episode_counter[cup_indices].sum().item())
            drill_success_time = (self.success_counter[drill_indices].sum().item(), self.episode_counter[drill_indices].sum().item())
            lipton_tea_success_time = (self.success_counter[lipton_tea_indices].sum().item(), self.episode_counter[lipton_tea_indices].sum().item())
            plate_holder_tea_success_time = (self.success_counter[plate_holder_tea_indices].sum().item(), self.episode_counter[plate_holder_tea_indices].sum().item())
            book_holder_3_tea_success_time = (self.success_counter[book_holder_3_tea_indices].sum().item(), self.episode_counter[book_holder_3_tea_indices].sum().item())
            phillips_screwdriver_tea_success_time = (self.success_counter[phillips_screwdriver_tea_indices].sum().item(), self.episode_counter[phillips_screwdriver_tea_indices].sum().item())
            Plastic_banana_tea_success_time = (self.success_counter[Plastic_banana_tea_indices].sum().item(), self.episode_counter[Plastic_banana_tea_indices].sum().item())
            clear_box_tea_success_time = (self.success_counter[clear_box_tea_indices].sum().item(), self.episode_counter[clear_box_tea_indices].sum().item())
            bowl_success_rate = min(bowl_success_time[0], bowl_success_time[1]) / max(bowl_success_time[1], 1)
            ball_success_rate = min(ball_success_time[0], ball_success_time[1]) / max(ball_success_time[1], 1)
            longbox_success_rate = min(longbox_success_time[0], longbox_success_time[1]) / max(longbox_success_time[1], 1)
            squarebox_success_rate = min(squarebox_success_time[0], squarebox_success_time[1]) / max(squarebox_success_time[1], 1)
            bottle_success_rate = min(bottle_success_time[0], bottle_success_time[1]) / max(bottle_success_time[1], 1)
            cup_success_rate = min(cup_success_time[0], cup_success_time[1]) / max(cup_success_time[1], 1)
            drill_success_rate = min(drill_success_time[0], drill_success_time[1]) / max(drill_success_time[1], 1)
            lipton_tea_success_rate = min(lipton_tea_success_time[0], lipton_tea_success_time[1]) / max(lipton_tea_success_time[1], 1)
            plate_holder_tea_success_rate = min(plate_holder_tea_success_time[0], plate_holder_tea_success_time[1]) / max(plate_holder_tea_success_time[1], 1)
            book_holder_3_tea_success_rate = min(book_holder_3_tea_success_time[0], book_holder_3_tea_success_time[1]) / max(book_holder_3_tea_success_time[1], 1)
            phillips_screwdriver_tea_success_rate = min(phillips_screwdriver_tea_success_time[0], phillips_screwdriver_tea_success_time[1]) / max(phillips_screwdriver_tea_success_time[1], 1)
            Plastic_banana_tea_success_rate = min(Plastic_banana_tea_success_time[0], Plastic_banana_tea_success_time[1]) / max(Plastic_banana_tea_success_time[1], 1)
            clear_box_tea_success_rate = min(clear_box_tea_success_time[0], clear_box_tea_success_time[1]) / max(clear_box_tea_success_time[1], 1)
            wandb_dict = {'success_rate': {'SuccessRate / Bowl': bowl_success_rate, 'SuccessRate / Ball': ball_success_rate, 'SuccessRate / LongBox': longbox_success_rate, 'SuccessRate / SquareBox': squarebox_success_rate, 'SuccessRate / Bottle': bottle_success_rate, 'SuccessRate / Cup': cup_success_rate, 'SuccessRate / Drill': drill_success_rate, 'SuccessRate / Lipton_tea': lipton_tea_success_rate, 'SuccessRate / Plate_holder': plate_holder_tea_success_rate, 'SuccessRate / Book_holder_3': book_holder_3_tea_success_rate, 'SuccessRate / Phillips_screwdriver': phillips_screwdriver_tea_success_rate, 'SuccessRate / Plastic_banana': Plastic_banana_tea_success_rate, 'SuccessRate / Clear_box': clear_box_tea_success_rate}}
            if self.cfg['env']['wandb']:
                self.extras.update(wandb_dict)
            else:
                print(wandb_dict)
                print('\n, Bowl count: {}\n, Ball count: {}\n, LongBox count: {}\n, SquareBox count: {}\n, Bottle count: {}\n, Cup count: {}\n, Drill count: {}\n, Lipton_tea count: {}\n, Plate_holder count: {}\n, Book_holder_3 count: {}\n, Phillips_screwdriver count: {}\n, Plastic_banana count: {}\n, Clear_box count: {}\n'.format(bowl_success_time[1], ball_success_time[1], longbox_success_time[1], squarebox_success_time[1], bottle_success_time[1], cup_success_time[1], drill_success_time[1], lipton_tea_success_time[1], plate_holder_tea_success_time[1], book_holder_3_tea_success_time[1], phillips_screwdriver_tea_success_time[1], Plastic_banana_tea_success_time[1], clear_box_tea_success_time[1]))
                self.episode_step_sum[env_ids] += self.one_epoch_step[env_ids]
                self.one_epoch_step[env_ids] = 0.0
                mean_step = (self.episode_step_sum[env_ids] / self.episode_counter[env_ids]).mean().item()
                global_avg_step = (self.episode_step_sum.sum() / self.episode_counter.sum()).item()
                print(f', global_avg_step: {global_avg_step}')
                print(f', mean_step: {mean_step}\n')
                success_time = (self.success_counter.sum().item(), self.episode_counter.sum().item())
                success_rate = min(success_time[0], success_time[1]) / max(success_time[1], 1)
                print('Total success rate', success_rate)
                cprint(f'\n########################################################################################################################################################################', 'yellow')

    def _reset_objs(self, env_ids):
        if len(env_ids) == 0:
            return
        self._cube_root_states[env_ids] = self._initial_cube_root_states[env_ids]
        self._cube_root_states[env_ids, 0] = self.cube_start_pose.p.x
        self._cube_root_states[env_ids, 1] = self.cube_start_pose.p.y
        self._cube_root_states[env_ids, 3] = self.cube_start_pose.r.x
        self._cube_root_states[env_ids, 4] = self.cube_start_pose.r.y
        self._cube_root_states[env_ids, 5] = self.cube_start_pose.r.z
        self._cube_root_states[env_ids, 6] = self.cube_start_pose.r.w
        self._cube_root_states[env_ids, 7:13] = 0.0
        self._cube_root_states[env_ids, 2] = self.table_heights[env_ids] + self.init_height[env_ids]
        rand_yaw_box = torch_rand_float(-1.2, 1.2, (len(env_ids), 1), device=self.device).squeeze(1)
        self._cube_root_states[env_ids, 3:7] = self.init_quat[env_ids]
        self._cube_root_states[env_ids, 7:13] = 0.0

    def _reset_table(self, env_ids):
        if len(env_ids) == 0:
            return
        self._table_root_states[env_ids] = self._initial_table_root_states[env_ids]
        self._table_root_states[env_ids, 0] = self.table_start_pose.p.x
        self._table_root_states[env_ids, 1] = self.table_start_pose.p.y
        self._table_root_states[env_ids, 3] = self.table_start_pose.r.x
        self._table_root_states[env_ids, 4] = self.table_start_pose.r.y
        self._table_root_states[env_ids, 5] = self.table_start_pose.r.z
        self._table_root_states[env_ids, 6] = self.table_start_pose.r.w
        self.table_commands[env_ids, 4] = torch_rand_float(0.2, 0.7, (len(env_ids), 1), device=self.device).squeeze(1) - self.table_dimz / 2.0
        self._table_root_states[env_ids, 2] = self.table_commands[env_ids, 4]
        self.table_heights[env_ids] = self.table_commands[env_ids, 4] + self.table_dimz / 2.0

    def _reset_actors(self, env_ids):
        self._reset_table(env_ids)
        self._reset_objs(env_ids)
        super()._reset_actors(env_ids)
        return

    def _reset_env_tensors(self, env_ids):
        super()._reset_env_tensors(env_ids)
        robot_ids_int64 = self._robot_actor_ids[env_ids]
        table_ids_int64 = self._table_actor_ids[env_ids]
        cube_ids_int64 = self._cube_actor_ids[env_ids]
        multi_ids_int64 = torch.cat([robot_ids_int64, table_ids_int64, cube_ids_int64], dim=0)
        multi_ids_int32 = multi_ids_int64.to(torch.int32)
        robot_ids_int32 = robot_ids_int64.to(torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self._dof_state), gymtorch.unwrap_tensor(robot_ids_int32), len(robot_ids_int64))
        self.gym.set_actor_root_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self._root_states), gymtorch.unwrap_tensor(multi_ids_int32), len(multi_ids_int64))
        self.gym.simulate(self.sim)
        self._refresh_sim_tensors()
        self.render()
        self.lifted_object[env_ids] = 0
        self.curr_height[env_ids] = 0.0
        self.highest_object[env_ids] = -1.0
        return

    def _refresh_sim_tensors(self):
        super()._refresh_sim_tensors()
        self._update_curr_dist()

    def _update_curr_dist(self):
        d = torch.norm(self.ee_pos - self._cube_root_states[:, :3], dim=-1)
        self.curr_dist[:] = d
        self.closest_dist = torch.where(self.closest_dist < 0, self.curr_dist, self.closest_dist)
        self.curr_height[:] = self._cube_root_states[:, 2] - self.table_heights - self.init_height
        self.highest_object = torch.where(self.highest_object < 0, self.curr_height, self.highest_object)

    def _compute_observations(self, env_ids=None):
        if env_ids is None:
            env_ids = to_torch(np.arange(self.num_envs), device=self.device, dtype=torch.long)
        obs, cube_vel_local_xyz = super()._compute_observations(env_ids)
        gripper_context = []
        grasp_predict_world_pos, grasp_predict_world_rpy = self.get_grasp_world(obs[..., -6:], env_ids)
        grasp_global_rot = quat_from_euler_xyz(grasp_predict_world_rpy[..., 0], grasp_predict_world_rpy[..., 1], grasp_predict_world_rpy[..., 2])
        base_quat = self._robot_root_states[env_ids, 3:7]
        base_quat = base_quat.unsqueeze(1).repeat(1, grasp_global_rot.shape[1], 1)
        base_quat_conj = quat_conjugate(base_quat)
        ee_grasp_local_orn_quat = quat_mul(base_quat_conj, grasp_global_rot)
        grasp_predict_local_rpy = quat_to_euler_zyx(ee_grasp_local_orn_quat)
        arm_base = self.arm_base[env_ids].unsqueeze(1).repeat(1, grasp_global_rot.shape[1], 1)
        relative_pos = grasp_predict_world_pos - arm_base
        grasp_predict_local_pos = quat_rotate_inverse_batched(base_quat, relative_pos)
        grasp_predict_local_pos[..., 2] = torch.clip(grasp_predict_local_pos[..., 2], -0.6, 0.6)
        grasp_predict_world_pos_flat = grasp_predict_local_pos.view(grasp_predict_local_pos.shape[0], -1)
        grasp_predict_world_rpy_flat = grasp_predict_local_rpy.view(grasp_predict_local_rpy.shape[0], -1)
        obs_new = torch.cat([obs[..., :-6], grasp_predict_world_pos_flat, grasp_predict_world_rpy_flat], dim=-1)
        self.obs_buf[env_ids] = torch.cat([self.feature_obs[env_ids, :], obs_new, *gripper_context, self.action_history_buf[env_ids, -1]], dim=-1)

    def _compute_robot_obs(self, env_ids=None):
        if env_ids is None:
            robot_root_state = self._robot_root_states
            table_root_state = self._table_root_states
            cube_root_state = self._cube_root_states
            body_pos = self._rigid_body_pos
            body_rot = self._rigid_body_rot
            body_vel = self._rigid_body_vel
            body_ang_vel = self._rigid_body_ang_vel
            dof_pos = self._dof_pos
            dof_vel = self._dof_vel
            commands = self.commands
            table_dim = torch.tensor([0.6, 1.0, self.table_dimz]).repeat(self.num_envs, 1).to(self.device)
            base_quat_yaw = self.base_yaw_quat
            spherical_center = self.get_ee_goal_spherical_center()
            ee_goal_cart = self.curr_ee_goal_cart
            ee_goal_orn_rpy = self.curr_ee_goal_orn_rpy
        else:
            robot_root_state = self._robot_root_states[env_ids]
            table_root_state = self._table_root_states[env_ids]
            cube_root_state = self._cube_root_states[env_ids]
            body_pos = self._rigid_body_pos[env_ids]
            body_rot = self._rigid_body_rot[env_ids]
            body_vel = self._rigid_body_vel[env_ids]
            body_ang_vel = self._rigid_body_ang_vel[env_ids]
            dof_pos = self._dof_pos[env_ids]
            dof_vel = self._dof_vel[env_ids]
            commands = self.commands[env_ids]
            table_dim = torch.tensor([self.table_dims.x, self.table_dims.y, self.table_dims.z]).repeat(len(env_ids), 1).to(self.device)
            base_quat_yaw = self.base_yaw_quat[env_ids]
            spherical_center = self.get_ee_goal_spherical_center()[env_ids]
            ee_goal_cart = self.curr_ee_goal_cart[env_ids]
            ee_goal_orn_rpy = self.curr_ee_goal_orn_rpy[env_ids]
            cube_vel = cube_root_state[:, 7:10]
            cube_angular = cube_root_state[:, 10:]
            cube_vel_local = quat_rotate_inverse(base_quat_yaw, cube_vel)
            cube_angular_local = quat_rotate_inverse(base_quat_yaw, cube_angular)
            ee_goal_global_cart = self.ee_goal_global_cart[env_ids]
            ee_goal_orn_quat = self.ee_goal_global_orn_quat[env_ids]
        obs = compute_robot_observations(robot_root_state, table_root_state, cube_root_state, body_pos, body_rot, body_vel, body_ang_vel, dof_pos, dof_vel, base_quat_yaw, spherical_center, commands, self.gripper_idx, table_dim, ee_goal_cart, ee_goal_orn_rpy, ee_goal_global_cart, ee_goal_orn_quat, True, False)
        cube_vel_local_xyz = obs[:, -3:]
        obs = obs[:, :-3]
        return (obs, cube_vel_local_xyz)

    def step(self, actions: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, Dict[str, Any]]:
        pred_dim = 0
        obj_move_prob = torch_rand_float(0, 1, (self.num_envs, 1), device=self.device).squeeze()
        changed_env_ids = torch.range(0, self.num_envs - 1, dtype=int, device=self.device)[obj_move_prob < self.obj_move_prob]
        self._reset_objs(changed_env_ids)
        self.extras['lifted_now'] = self.lifted_now.unsqueeze(-1) * 2 - 1
        res = super().step(actions)
        pred_lift = actions[..., -1] > 0
        return res

    def check_termination(self):
        super().check_termination()
        cube_height = self._cube_root_states[:, 2]
        box_pos = self._cube_root_states[:, :3]
        d1 = torch.norm(box_pos - self.ee_pos, dim=-1)
        evaluation_initial_z = None
        if evaluation_initial_z is None:
            self.lifted_now = torch.logical_and(cube_height - self.table_heights > 0.03 / 2 + self.lifted_success_threshold, d1 < 0.2)
            lifted_object = torch.logical_and(cube_height - self.table_heights - self.init_height > self.lifted_success_threshold, d1 < 0.2)
        else:
            self.lifted_now = (cube_height - evaluation_initial_z > 0.35) & (d1 < 0.2)
            lifted_object = self.lifted_now.clone()
        self.reset_buf = torch.where(~self.lifted_now & self.lifted_object, torch.ones_like(self.reset_buf), self.reset_buf)
        self.lifted_object = lifted_object
        z_cube = self._cube_root_states[:, 2]
        cube_falls = z_cube + 0.015 < self.table_heights
        self.reset_buf[:] = self.reset_buf | cube_falls
        if self.enable_camera:
            robot_head_dir = quat_apply(self.base_yaw_quat, torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1))
            cube_dir = self._cube_root_states[:, :3] - self._robot_root_states[:, :3]
            cube_dir[:, 2] = 0
            cube_dir = cube_dir / torch.norm(cube_dir, dim=-1).unsqueeze(-1)
            deviate_much = torch.sum(robot_head_dir * cube_dir, dim=-1) < 0.0
            fov_camera_pos = self._robot_root_states[:, :3] + quat_apply(self._robot_root_states[:, 3:7], torch.tensor(self.cfg['sensor']['onboard_camera']['position'], device=self.device).repeat(self.num_envs, 1))
            too_close_table = fov_camera_pos[:, 0] > 0.0
            self.reset_buf = self.reset_buf | deviate_much | too_close_table

@torch.jit.script
def compute_robot_observations(robot_root_state: Tensor, table_root_state: Tensor, cube_root_state: Tensor, body_pos: Tensor, body_rot: Tensor, body_vel: Tensor, body_ang_vel: Tensor, dof_pos: Tensor, dof_vel: Tensor, base_quat_yaw: Tensor, spherical_center: Tensor, commands: Tensor, gripper_idx: int, table_dim: Tensor, ee_goal_cart: Tensor, ee_goal_orn_rpy: Tensor, ee_goal_global_cart: Tensor, ee_goal_orn_quat: Tensor, use_roboinfo: bool, floating_base: bool) -> torch.Tensor:
    cube_pos = cube_root_state[:, :3]
    cube_orn = cube_root_state[:, 3:7]
    cube_rpy = torch.stack(euler_from_quat(cube_orn), dim=-1)
    cube_vel = cube_root_state[:, 7:10]
    cube_angular = cube_root_state[:, 10:]
    car_mainbody_vel = table_root_state[:, 7:10]
    car_mainbody_angular = table_root_state[:, 10:]
    ee_pos = body_pos[..., gripper_idx, :]
    ee_rot = body_rot[..., gripper_idx, :]
    ee_vel = body_vel[..., gripper_idx, :]
    ee_ang_vel = body_ang_vel[..., gripper_idx, :]
    if use_roboinfo:
        dof_pos = dof_pos[..., :]
        dof_vel = dof_vel[..., :-1] * 0.05
        if not floating_base:
            dof_pos = reindex_all(dof_pos)
            dof_vel = reindex_all(dof_vel)
    else:
        dof_pos = dof_pos[..., 12:-1]
        dof_vel = dof_vel[..., 12:-1]
    base_quat = robot_root_state[:, 3:7]
    arm_base_local = torch.tensor([0.3, 0.0, 0.09], device=robot_root_state.device).repeat(robot_root_state.shape[0], 1)
    arm_base = quat_apply(base_quat, arm_base_local) + robot_root_state[:, :3]
    cube_pos_local = quat_rotate_inverse(base_quat_yaw, cube_pos - arm_base)
    cube_pos_local[:, 2] = cube_pos[:, 2]
    cube_orn_local = quat_mul(quat_conjugate(base_quat_yaw), cube_orn)
    cube_orn_local_rpy = torch.stack(euler_from_quat(cube_orn_local), dim=-1)
    cube_vel_local = quat_rotate_inverse(base_quat_yaw, cube_vel)
    cube_angular_local = quat_rotate_inverse(base_quat_yaw, cube_angular)
    car_mainbody_vel_local = quat_rotate_inverse(base_quat_yaw, car_mainbody_vel)
    car_mainbody_angular_local = quat_rotate_inverse(base_quat_yaw, car_mainbody_angular)
    car_mainbody_vel_local[..., 0] = -car_mainbody_vel[..., 1]
    car_mainbody_vel_local[..., 1] = car_mainbody_vel[..., 0]
    car_mainbody_angular_local[..., 0] = -car_mainbody_angular[..., 1]
    car_mainbody_angular_local[..., 0] = car_mainbody_angular[..., 0]
    table_pos_local = quat_rotate_inverse(base_quat_yaw, table_root_state[:, :3] - spherical_center)
    table_orn_local = quat_mul(quat_conjugate(base_quat_yaw), table_root_state[:, 3:7])
    table_dim_local = quat_rotate_inverse(base_quat_yaw, table_dim)
    ee_pos_local = quat_rotate_inverse(base_quat, ee_pos - arm_base)
    ee_rot_local = quat_mul(quat_conjugate(base_quat), ee_rot)
    ee_rot_local_rpy = torch.stack(euler_from_quat(ee_rot_local), dim=-1)
    robot_vel_local = quat_rotate_inverse(base_quat_yaw, robot_root_state[:, 7:10])
    cube_vel_local_xyz = cube_vel_local - robot_vel_local
    cube_vel_local = cube_vel_local_xyz[..., :2]
    obs = torch.cat((cube_pos_local, cube_orn_local_rpy, ee_pos_local, ee_rot_local_rpy, dof_pos, dof_vel, commands, ee_goal_cart, ee_goal_orn_rpy, robot_vel_local, cube_vel_local, cube_pos, cube_rpy, cube_vel_local_xyz), dim=-1)
    obs_have_cube_vel = torch.cat((cube_pos_local, cube_orn_local_rpy, car_mainbody_vel_local, car_mainbody_angular_local, ee_pos_local, ee_rot_local_rpy, dof_pos, dof_vel, commands, ee_goal_cart, ee_goal_orn_rpy, robot_vel_local), dim=-1)
    return obs
