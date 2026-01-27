import numpy as np
import torch
import torch.nn.functional as F
import utils

from torch import nn

class DoubleQCritic(nn.Module):
    """Critic network, employes double Q-learning."""
    def __init__(self, obs_dim, action_dim, hidden_dim, hidden_depth):
        super().__init__()

        self.Q1 = utils.mlp(obs_dim + action_dim, hidden_dim, 1, hidden_depth)
        self.Q2 = utils.mlp(obs_dim + action_dim, hidden_dim, 1, hidden_depth)

        self.outputs = dict()
        self.apply(utils.weight_init)

    def forward(self, obs, action):
        assert obs.size(0) == action.size(0)

        obs_action = torch.cat([obs, action], dim=-1)
        q1 = self.Q1(obs_action)
        q2 = self.Q2(obs_action)

        self.outputs['q1'] = q1
        self.outputs['q2'] = q2

        return q1, q2

    def log(self, logger, step):
        for k, v in self.outputs.items():
            logger.log_histogram(f'train_critic/{k}_hist', v, step)

        assert len(self.Q1) == len(self.Q2)
        for i, (m1, m2) in enumerate(zip(self.Q1, self.Q2)):
            assert type(m1) == type(m2)
            if type(m1) is nn.Linear:
                logger.log_param(f'train_critic/q1_fc{i}', m1, step)
                logger.log_param(f'train_critic/q2_fc{i}', m2, step)
                
class EnsembleQCritic(nn.Module):
    """Critic network, employes double Q-learning."""
    def __init__(self, obs_dim, action_dim, hidden_dim, hidden_depth,ensemble_num):
        super().__init__()

        self.Q1 = utils.mlp(obs_dim + action_dim, hidden_dim, ensemble_num, hidden_depth)
        self.Q2 = utils.mlp(obs_dim + action_dim, hidden_dim, ensemble_num, hidden_depth)

        self.outputs = dict()
        self.apply(utils.weight_init)

    def forward(self, obs, action):
        assert obs.size(0) == action.size(0)

        obs_action = torch.cat([obs, action], dim=-1)
        q1 = self.Q1(obs_action)
        q2 = self.Q2(obs_action)

        self.outputs['q1'] = q1
        self.outputs['q2'] = q2

        return q1, q2

    def log(self, logger, step):
        for k, v in self.outputs.items():
            logger.log_histogram(f'train_encritic/{k}_hist', v, step)

        assert len(self.Q1) == len(self.Q2)
        for i, (m1, m2) in enumerate(zip(self.Q1, self.Q2)):
            assert type(m1) == type(m2)
            if type(m1) is nn.Linear:
                logger.log_param(f'train_encritic/q1_fc{i}', m1, step)
                logger.log_param(f'train_encritic/q2_fc{i}', m2, step)
                
class SingleQCritic(nn.Module):
    """Critic network, employes double Q-learning."""
    def __init__(self, obs_dim, action_dim, hidden_dim, hidden_depth):
        super().__init__()

        self.Q1 = utils.mlp(obs_dim + action_dim, hidden_dim, 1, hidden_depth)

        self.outputs = dict()
        self.apply(utils.weight_init)

    def forward(self, obs, action):
        assert obs.size(0) == action.size(0)

        obs_action = torch.cat([obs, action], dim=-1)
        q1 = self.Q1(obs_action)

        self.outputs['q1'] = q1

        return q1

    def log(self, logger, step):
        for k, v in self.outputs.items():
            logger.log_histogram(f'train_critic/{k}_hist', v, step)

        for i, m1 in enumerate(self.Q1):
            # assert type(m1) == type(m2)
            if type(m1) is nn.Linear:
                logger.log_param(f'train_critic/q1_fc{i}', m1, step)
                # logger.log_param(f'train_critic/q2_fc{i}', m2, step)
             
class DoubleValue(nn.Module):
    """Critic network, employes double Q-learning."""
    def __init__(self, obs_dim, hidden_dim, hidden_depth):
        super().__init__()

        self.V1 = utils.mlp(obs_dim , hidden_dim, 1, hidden_depth)
        self.V2 = utils.mlp(obs_dim, hidden_dim, 1, hidden_depth)

        self.outputs = dict()
        self.apply(utils.weight_init)

    def forward(self, obs):
        # assert obs.size(0) == action.size(0)

        v1 = self.V1(obs)
        v2 = self.V2(obs)

        self.outputs['v1'] = v1
        self.outputs['v2'] = v2

        return v1, v2

    def log(self, logger, step):
        for k, v in self.outputs.items():
            logger.log_histogram(f'train_value/{k}_hist', v, step)
        assert len(self.V1) == len(self.V2)
        for i, (m1, m2) in enumerate(zip(self.V1, self.V2)):
            assert type(m1) == type(m2)
            if type(m1) is nn.Linear:
                logger.log_param(f'train_value/v1_fc{i}', m1, step)
                logger.log_param(f'train_value/v2_fc{i}', m2, step)   
                
class SingleValue(nn.Module):
    """Critic network, employes double Q-learning."""
    def __init__(self, obs_dim, hidden_dim, hidden_depth):
        super().__init__()

        self.V1 = utils.mlp(obs_dim, hidden_dim, 1, hidden_depth)

        self.outputs = dict()
        self.apply(utils.weight_init)

    def forward(self, obs):
        v1 = self.V1(obs)

        self.outputs['v1'] = v1

        return v1

    def log(self, logger, step):
        for k, v in self.outputs.items():
            logger.log_histogram(f'train_value/{k}_hist', v, step)

        for i, m1 in enumerate(self.V1):
            if type(m1) is nn.Linear:
                logger.log_param(f'train_value/v1_fc{i}', m1, step)
                
class WorldModel(nn.Module):
    """Critic network, employes double Q-learning."""
    def __init__(self, obs_dim, action_dim, hidden_dim, hidden_depth,ensemble_num = 1):
        super().__init__()
        self.ensemblenum = ensemble_num

        self.wm = utils.mlp(obs_dim + action_dim, hidden_dim, obs_dim*ensemble_num, hidden_depth)

        self.outputs = dict()
        self.apply(utils.weight_init)

    def forward(self, obs, action):
        assert obs.size(0) == action.size(0)

        obs_action = torch.cat([obs, action], dim=-1)
        
        next_obs = self.wm(obs_action).view(*obs.shape,self.ensemblenum)#... * n
       
        return next_obs

    def log(self, logger, step):
        for k, v in self.outputs.items():
            logger.log_histogram(f'train_critic/{k}_hist', v, step)

        # assert len(self.Q1) == len(self.Q2)
        for i, wm in enumerate(self.wm):
           
            if type(wm) is nn.Linear:
                logger.log_param(f'train_wm/wm{i}', wm, step)
                # logger.log_param(f'train_critic/q2_fc{i}', m2, step)