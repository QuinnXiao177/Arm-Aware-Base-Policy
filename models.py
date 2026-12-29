# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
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
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin


import numpy as np
import torch
import torch.nn as nn
from termcolor import cprint

class StateHistoryEncoder(nn.Module):

    def __init__(self, activation_fn, input_size, tsteps, output_size, tanh_encoder_output=False):
        super(StateHistoryEncoder, self).__init__()
        self.activation_fn = activation_fn
        self.tsteps = tsteps
        channel_size = 10
        self.encoder = nn.Sequential(nn.Linear(input_size, 3 * channel_size), self.activation_fn)
        if tsteps == 50:
            self.conv_layers = nn.Sequential(nn.Conv1d(in_channels=3 * channel_size, out_channels=2 * channel_size, kernel_size=8, stride=4), self.activation_fn, nn.Conv1d(in_channels=2 * channel_size, out_channels=channel_size, kernel_size=5, stride=1), self.activation_fn, nn.Conv1d(in_channels=channel_size, out_channels=channel_size, kernel_size=5, stride=1), self.activation_fn, nn.Flatten())
        elif tsteps == 10:
            self.conv_layers = nn.Sequential(nn.Conv1d(in_channels=3 * channel_size, out_channels=2 * channel_size, kernel_size=4, stride=2), self.activation_fn, nn.Conv1d(in_channels=2 * channel_size, out_channels=channel_size, kernel_size=2, stride=1), self.activation_fn, nn.Flatten())
        elif tsteps == 20:
            self.conv_layers = nn.Sequential(nn.Conv1d(in_channels=3 * channel_size, out_channels=2 * channel_size, kernel_size=6, stride=2), self.activation_fn, nn.Conv1d(in_channels=2 * channel_size, out_channels=channel_size, kernel_size=4, stride=2), self.activation_fn, nn.Flatten())
        else:
            raise ValueError('tsteps must be 10, 20 or 50')
        self.linear_output = nn.Sequential(nn.Linear(channel_size * 3, output_size), self.activation_fn)

    def forward(self, obs):
        nd = obs.shape[0]
        T = self.tsteps
        projection = self.encoder(obs.reshape([nd * T, -1]))
        output = self.conv_layers(projection.reshape([nd, T, -1]).permute((0, 2, 1)))
        output = self.linear_output(output)
        return output

class ActorCritic(nn.Module):
    is_recurrent = False

    def __init__(self, num_actor_obs, num_critic_obs, num_actions, actor_hidden_dims=[256, 256, 256], critic_hidden_dims=[256, 256, 256], priv_encoder_dims=[64, 20], activation='elu', init_std=1, **kwargs):
        super(ActorCritic, self).__init__()
        leg_control_head_hidden_dims = kwargs['leg_control_head_hidden_dims']
        arm_control_head_hidden_dims = kwargs['arm_control_head_hidden_dims']
        self.num_leg_actions = kwargs['num_leg_actions']
        self.num_arm_actions = kwargs['num_arm_actions']
        adaptive_arm_gains = kwargs['adaptive_arm_gains']
        adaptive_arm_gains_scale = kwargs['adaptive_arm_gains_scale']
        num_priv = kwargs['num_priv']
        num_hist = kwargs['num_hist']
        num_prop = kwargs['num_prop']
        if adaptive_arm_gains:
            self.num_arm_actions *= 2
        activation = get_activation(activation)
        mlp_input_dim_a = num_actor_obs
        mlp_input_dim_c = num_critic_obs

        class Actor(nn.Module):

            def __init__(self, mlp_input_dim_a, actor_hidden_dims, activation, leg_control_head_hidden_dims, arm_control_head_hidden_dims, num_leg_actions, num_arm_actions, adaptive_arm_gains, adaptive_arm_gains_scale, num_priv, num_hist, num_prop, priv_encoder_dims, output_tanh=False):
                super().__init__()
                self.adaptive_arm_gains = adaptive_arm_gains
                self.adaptive_arm_gains_scale = adaptive_arm_gains_scale
                self.num_arm_actions = num_arm_actions
                if len(priv_encoder_dims) > 0:
                    priv_encoder_layers = []
                    priv_encoder_layers.append(nn.Linear(num_priv, priv_encoder_dims[0]))
                    priv_encoder_layers.append(activation)
                    for l in range(len(priv_encoder_dims) - 1):
                        priv_encoder_layers.append(nn.Linear(priv_encoder_dims[l], priv_encoder_dims[l + 1]))
                        priv_encoder_layers.append(activation)
                    self.priv_encoder = nn.Sequential(*priv_encoder_layers)
                    priv_encoder_output_dim = priv_encoder_dims[-1]
                else:
                    self.priv_encoder = nn.Identity()
                    priv_encoder_output_dim = num_priv
                self.num_priv = num_priv
                self.num_hist = num_hist
                self.num_prop = num_prop
                self.history_encoder = StateHistoryEncoder(activation, mlp_input_dim_a, num_hist, priv_encoder_output_dim)
                if len(actor_hidden_dims) > 0:
                    actor_layers = []
                    actor_layers.append(nn.Linear(mlp_input_dim_a + priv_encoder_output_dim, actor_hidden_dims[0]))
                    actor_layers.append(activation)
                    for l in range(len(actor_hidden_dims) - 1):
                        actor_layers.append(nn.Linear(actor_hidden_dims[l], actor_hidden_dims[l + 1]))
                        actor_layers.append(activation)
                    self.actor_backbone = nn.Sequential(*actor_layers)
                    actor_backbone_output_dim = actor_hidden_dims[-1]
                else:
                    self.actor_backbone = nn.Identity()
                    actor_backbone_output_dim = mlp_input_dim_a + priv_encoder_output_dim
                actor_leg_layers = []
                actor_leg_layers.append(nn.Linear(actor_backbone_output_dim, leg_control_head_hidden_dims[0]))
                actor_leg_layers.append(activation)
                for l in range(len(leg_control_head_hidden_dims)):
                    if l == len(leg_control_head_hidden_dims) - 1:
                        actor_leg_layers.append(nn.Linear(leg_control_head_hidden_dims[l], num_leg_actions))
                        if output_tanh:
                            actor_leg_layers.append(nn.Tanh())
                    else:
                        actor_leg_layers.append(nn.Linear(leg_control_head_hidden_dims[l], leg_control_head_hidden_dims[l + 1]))
                        actor_leg_layers.append(activation)
                self.actor_leg_control_head = nn.Sequential(*actor_leg_layers)
                actor_arm_layers = []
                actor_arm_layers.append(nn.Linear(actor_backbone_output_dim, arm_control_head_hidden_dims[0]))
                actor_arm_layers.append(activation)
                for l in range(len(arm_control_head_hidden_dims)):
                    if l == len(arm_control_head_hidden_dims) - 1:
                        actor_arm_layers.append(nn.Linear(arm_control_head_hidden_dims[l], num_arm_actions))
                        if output_tanh:
                            actor_arm_layers.append(nn.Tanh())
                    else:
                        actor_arm_layers.append(nn.Linear(arm_control_head_hidden_dims[l], arm_control_head_hidden_dims[l + 1]))
                        actor_arm_layers.append(activation)
                self.actor_arm_control_head = nn.Sequential(*actor_arm_layers)

            def forward(self, obs, hist_encoding=False):
                obs_prop = obs[:, :self.num_prop]
                if hist_encoding:
                    latent = self.infer_hist_latent(obs)
                else:
                    latent = self.infer_priv_latent(obs)
                backbone_input = torch.cat([obs_prop, latent], dim=1)
                backbone_output = self.actor_backbone(backbone_input)
                leg_output = self.actor_leg_control_head(backbone_output)
                arm_output = self.actor_arm_control_head(backbone_output)
                if self.adaptive_arm_gains:
                    gains = self.adaptive_arm_gains_scale * arm_output[:, self.num_arm_actions // 2:]
                    arm_output = torch.cat([arm_output[:, :self.num_arm_actions // 2], gains], dim=-1)
                return torch.cat([leg_output, arm_output], dim=-1)

            def infer_priv_latent(self, obs):
                priv = obs[:, self.num_prop:self.num_prop + self.num_priv]
                return self.priv_encoder(priv)

            def infer_hist_latent(self, obs):
                hist = obs[:, -self.num_hist * self.num_prop:]
                return self.history_encoder(hist.view(-1, self.num_hist, self.num_prop))
        self.actor = Actor(mlp_input_dim_a, actor_hidden_dims, activation, leg_control_head_hidden_dims, arm_control_head_hidden_dims, self.num_leg_actions, self.num_arm_actions, adaptive_arm_gains, adaptive_arm_gains_scale, num_priv, num_hist, num_prop, priv_encoder_dims, output_tanh=kwargs['output_tanh'])
        print(f'Actor MLP: {self.actor}')

    def act_inference(self, observations, hist_encoding=False):
        actions_mean = self.actor(observations, hist_encoding)
        return actions_mean

def get_activation(act_name):
    if act_name == 'elu':
        return nn.ELU()
    elif act_name == 'selu':
        return nn.SELU()
    elif act_name == 'relu':
        return nn.ReLU()
    elif act_name == 'crelu':
        return nn.ReLU()
    elif act_name == 'lrelu':
        return nn.LeakyReLU()
    elif act_name == 'tanh':
        return nn.Tanh()
    elif act_name == 'sigmoid':
        return nn.Sigmoid()
    else:
        print('invalid activation function!')
        return None

class PredictAttentionSelector(nn.Module):

    def __init__(self, d_model=64):
        super().__init__()
        self.key_proj = nn.Linear(6, d_model)
        self.value_proj = nn.Linear(6, d_model)
        self.query_proj = nn.Linear(134, d_model)
        self.output_proj = nn.Linear(d_model, 6)

    def attention_forward(self, grasps, obj_feat, pose):
        B, N, _ = grasps.shape
        context = torch.cat([obj_feat, pose], dim=-1)
        Q = self.query_proj(context).unsqueeze(1)
        K = self.key_proj(grasps)
        V = self.value_proj(grasps)
        attn = torch.softmax(Q @ K.transpose(-2, -1) / np.sqrt(K.size(-1)), dim=-1)
        weighted = attn @ V
        selected_grasp = self.output_proj(weighted.squeeze(1))
        return selected_grasp

class SharedCNNBackbone(nn.Module):

    def __init__(self, feature_dim=64):
        super().__init__()
        activation = nn.ELU()
        self.encoder = nn.Sequential(nn.Conv2d(in_channels=2, out_channels=16, kernel_size=5), nn.MaxPool2d(2, 2), activation, nn.Conv2d(16, 32, kernel_size=3), activation)
        flat_size = 32 * 23 * 44
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(flat_size, 128), activation, nn.Linear(128, feature_dim))

    def forward(self, x):
        x = self.encoder(x)
        x = self.fc(x)
        return x

class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_len=10):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class GuidedTransformerBlock(nn.Module):

    def __init__(self, feature_dim, num_heads=2, num_layers=2, dropout=0.1, robot_state_dim=61):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model=feature_dim, nhead=num_heads, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.pos_enc = PositionalEncoding(feature_dim)
        self.state_proj = nn.Linear(robot_state_dim, out_features=feature_dim)

    def forward(self, feats, robot_state):
        B, T, D = feats.shape
        x = self.pos_enc(feats)
        state_tok = self.state_proj(robot_state).unsqueeze(1)
        x = torch.cat([state_tok, x], dim=1)
        y = self.transformer(x)
        return y[:, 1:].mean(dim=1)

class TeacherPolicy(PredictAttentionSelector):

    def __init__(self, observation_space, action_space, device, num_features=1024, encode_dim=128, *args):
        nn.Module.__init__(self)
        self.num_observations = int(np.prod(observation_space.shape))
        self.num_actions = int(np.prod(action_space.shape))
        PredictAttentionSelector.__init__(self, d_model=64)
        self.num_features = num_features
        self.encode_dim = encode_dim
        self.cube_object_num = 30
        self.notrain_obs_num = 3 * self.cube_object_num + 3 * self.cube_object_num
        if num_features > 0:
            self.feature_encoder = nn.Sequential(nn.Linear(self.num_features, 512), nn.ELU(), nn.Linear(512, self.encode_dim))
        self.net = nn.Sequential(nn.Linear(self.num_observations - self.num_features + self.encode_dim - self.notrain_obs_num + 6 - 0, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, self.num_actions))
        cprint(f'self.num_observations is {self.num_observations}', 'yellow')
        self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))

    def compute(self, inputs, role):
        action_dim = self.num_actions
        tail_dim = action_dim + 0
        grasp_predict_local_pos_flat = inputs['states'][..., -6 * self.cube_object_num - tail_dim:-3 * self.cube_object_num - tail_dim]
        grasp_predict_local_rpy_flat = inputs['states'][..., -3 * self.cube_object_num - tail_dim:-tail_dim]
        grasp_predict_local_pos = grasp_predict_local_pos_flat.view(-1, self.cube_object_num, 3)
        grasp_predict_local_rpy = grasp_predict_local_rpy_flat.view(-1, self.cube_object_num, 3)
        grasp_predict_local = torch.cat([grasp_predict_local_pos, grasp_predict_local_rpy], dim=-1)
        cube_local_pos_rpy = inputs['states'][..., self.num_features:self.num_features + 6]
        last_action = inputs['states'][..., -action_dim:]
        gripper_context = None
        outputs = {}
        if self.num_features > 0:
            features_encode = self.feature_encoder(inputs['states'][..., :self.num_features])
            right_predict_point = self.attention_forward(grasps=grasp_predict_local, obj_feat=features_encode, pose=cube_local_pos_rpy)
            outputs['right_predict_point'] = right_predict_point
            actions = self.net(torch.cat([inputs['states'][..., self.num_features:-self.notrain_obs_num - tail_dim], last_action, features_encode, right_predict_point], dim=-1))
        else:
            actions = self.net(inputs['states'])
        return (actions, self.log_std_parameter, outputs)

class StudentPolicy(nn.Module):

    def __init__(self, observation_space, action_space, device):
        img_height, img_width, frames, modalities, views = (54, 96, 3, 2, 2)
        vision_dim, robot_state_dim, extra_state_dim = (64, 61, 0)
        nn.Module.__init__(self)
        self.num_observations = int(np.prod(observation_space.shape))
        self.num_actions = int(np.prod(action_space.shape))
        self.img_h = img_height
        self.img_w = img_width
        self.frames = frames
        self.modalities = modalities
        self.views = views
        self.vision_dim = vision_dim
        self.robot_state_dim = int(robot_state_dim)
        self.state_dim = 61 + 0
        self.action_dim = action_space.shape[0]
        self.shared_cnn = SharedCNNBackbone(feature_dim=vision_dim)
        self.transformer_arm = GuidedTransformerBlock(feature_dim=vision_dim, robot_state_dim=61)
        self.transformer_base = GuidedTransformerBlock(feature_dim=vision_dim, robot_state_dim=61)
        self.arm_proj = nn.Linear(vision_dim, vision_dim)
        self.base_proj = nn.Linear(vision_dim, vision_dim)
        self.base_fusion_dim = vision_dim * 2 + 61
        decision_extra_dim = 0
        action_feature_dim = self.base_fusion_dim + decision_extra_dim
        self.action_head = nn.Sequential(nn.Linear(action_feature_dim, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, self.action_dim))
        self.residual_mlp = nn.Sequential(nn.Linear(action_feature_dim + self.action_dim, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, self.num_actions))
        self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))

    def compute(self, inputs, role):
        states_raw = inputs['states']
        state_features = states_raw[..., -61:]
        robot_state = state_features[..., :61]
        cube_state_extra = state_features[..., 61:]
        img_flat = states_raw[..., :-61]
        B = img_flat.shape[0]
        c = 2 * 3 * 2
        images = img_flat.view(B, c, 54, 96)
        base_imgs = images[:, [0, 2, 4, 6, 8, 10], :, :]
        arm_imgs = images[:, [1, 3, 5, 7, 9, 11], :, :]

        def extract_feats(x):
            x = x.view(B * 3, 2, 54, 96)
            feats = self.shared_cnn(x)
            feats = feats.view(B, 3, -1)
            return feats
        arm_seq = extract_feats(arm_imgs)
        base_seq = extract_feats(base_imgs)
        outputs = {}
        decision_extras = []
        arm_feat = self.transformer_arm(arm_seq, robot_state)
        base_feat = self.transformer_base(base_seq, robot_state)
        arm_feat = self.arm_proj(arm_feat)
        base_feat = self.base_proj(base_feat)
        fusion = torch.cat([arm_feat, base_feat, robot_state], dim=1)
        action_features = torch.cat([fusion, *decision_extras], dim=1) if decision_extras else fusion
        actions = self.action_head(action_features)
        residual_actions = self.residual_mlp(torch.cat([action_features, actions], dim=1))
        actions += residual_actions
        return (actions, residual_actions, outputs)
