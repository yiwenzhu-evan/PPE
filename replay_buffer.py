import numpy as np
import torch
import utils

class ReplayBuffer(object):
    """Buffer to store environment transitions."""
    def __init__(self, obs_shape, action_shape, capacity, device, window=1):
        self.capacity = capacity
        self.device = device

        # the proprioceptive obs is stored as float32, pixels obs as uint8
        obs_dtype = np.float32 if len(obs_shape) == 1 else np.uint8

        self.obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.next_obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.empty((capacity, *action_shape), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.not_dones = np.empty((capacity, 1), dtype=np.float32)
        self.not_dones_no_max = np.empty((capacity, 1), dtype=np.float32)
        self.window = window

        self.idx = 0
        self.last_save = 0
        self.full = False

    def __len__(self):
        return self.capacity if self.full else self.idx

    def add(self, obs, action, reward, next_obs, done, done_no_max):
        np.copyto(self.obses[self.idx], obs)
        np.copyto(self.actions[self.idx], action)
        np.copyto(self.rewards[self.idx], reward)
        np.copyto(self.next_obses[self.idx], next_obs)
        np.copyto(self.not_dones[self.idx], not done)
        np.copyto(self.not_dones_no_max[self.idx], not done_no_max)

        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0
    
    def add_batch(self, obs, action, reward, next_obs, done, done_no_max):
        
        next_index = self.idx + self.window
        if next_index >= self.capacity:
            self.full = True
            maximum_index = self.capacity - self.idx
            np.copyto(self.obses[self.idx:self.capacity], obs[:maximum_index])
            np.copyto(self.actions[self.idx:self.capacity], action[:maximum_index])
            np.copyto(self.rewards[self.idx:self.capacity], reward[:maximum_index])
            np.copyto(self.next_obses[self.idx:self.capacity], next_obs[:maximum_index])
            np.copyto(self.not_dones[self.idx:self.capacity], done[:maximum_index] <= 0)
            np.copyto(self.not_dones_no_max[self.idx:self.capacity], done_no_max[:maximum_index] <= 0)
            remain = self.window - (maximum_index)
            if remain > 0:
                np.copyto(self.obses[0:remain], obs[maximum_index:])
                np.copyto(self.actions[0:remain], action[maximum_index:])
                np.copyto(self.rewards[0:remain], reward[maximum_index:])
                np.copyto(self.next_obses[0:remain], next_obs[maximum_index:])
                np.copyto(self.not_dones[0:remain], done[maximum_index:] <= 0)
                np.copyto(self.not_dones_no_max[0:remain], done_no_max[maximum_index:] <= 0)
            self.idx = remain
        else:
            np.copyto(self.obses[self.idx:next_index], obs)
            np.copyto(self.actions[self.idx:next_index], action)
            np.copyto(self.rewards[self.idx:next_index], reward)
            np.copyto(self.next_obses[self.idx:next_index], next_obs)
            np.copyto(self.not_dones[self.idx:next_index], done <= 0)
            np.copyto(self.not_dones_no_max[self.idx:next_index], done_no_max <= 0)
            self.idx = next_index
        
    def relabel_with_predictor(self, predictor,pi = None):
        batch_size = 200
        total_iter = int(self.idx/batch_size)
        
        if self.idx > batch_size*total_iter:
            total_iter += 1
            
        for index in range(total_iter):
            last_index = (index+1)*batch_size
            if (index+1)*batch_size > self.idx:
                last_index = self.idx
                
            obses = self.obses[index*batch_size:last_index]
            actions = self.actions[index*batch_size:last_index]
            inputs = np.concatenate([obses, actions], axis=-1)
            if not pi:
                pred_reward = predictor.r_hat_batch(inputs)
            else:
                pred_reward = predictor.r_hat_batch(inputs,pi)
            self.rewards[index*batch_size:last_index] = pred_reward
            
    def sample(self, batch_size):
        idxs = np.random.randint(0,
                                 self.capacity if self.full else self.idx,
                                 size=batch_size)

        obses = torch.as_tensor(self.obses[idxs], device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_obses = torch.as_tensor(self.next_obses[idxs],
                                     device=self.device).float()
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)
        not_dones_no_max = torch.as_tensor(self.not_dones_no_max[idxs],
                                           device=self.device)

        return obses, actions, rewards, next_obses, not_dones, not_dones_no_max
    
    def sample_state_ent(self, batch_size):
        idxs = np.random.randint(0,
                                 self.capacity if self.full else self.idx,
                                 size=batch_size)

        obses = torch.as_tensor(self.obses[idxs], device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_obses = torch.as_tensor(self.next_obses[idxs],
                                     device=self.device).float()
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)
        not_dones_no_max = torch.as_tensor(self.not_dones_no_max[idxs],
                                           device=self.device)
        
        if self.full:
            full_obs = self.obses
        else:
            full_obs = self.obses[: self.idx]
        full_obs = torch.as_tensor(full_obs, device=self.device)
        
        return obses, full_obs, actions, rewards, next_obses, not_dones, not_dones_no_max
    
    def save_data(self,dir,info):
        # import pandas as pd
        import h5py
        import os
        if not os.path.exists(dir):
            os.makedirs(dir,exist_ok=True)
        with h5py.File(dir+'/rb_{}.h5'.format(info), 'w') as f:
            # for key, value in self.inputs.items():
            f.create_dataset('obs', data=np.array(self.obses))
            f.create_dataset('index', data=np.array(self.idx))
            
        # for key, value in self.targets.items():
            # f.create_dataset('targets', data=np.array(self.targets_data[:-1]))
            
        # with h5py.File(dir+'/labels_{}.h5'.format(info), 'w') as f:
        #     f.create_dataset('buffer_seg1', data=self.buffer_seg1)
        #     f.create_dataset('buffer_seg2', data=self.buffer_seg2)
        #     f.create_dataset('buffer_label', data=self.buffer_label)
        
class ReplayBuffer_QPA(object):
    """Buffer to store environment transitions."""
    def __init__(self, obs_shape, action_shape, capacity, device, window=1, max_episode_len=1000):
        self.capacity = capacity
        self.device = device

        # the proprioceptive obs is stored as float32, pixels obs as uint8
        obs_dtype = np.float32 if len(obs_shape) == 1 else np.uint8

        self.obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.next_obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.empty((capacity, *action_shape), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.not_dones = np.empty((capacity, 1), dtype=np.float32)
        self.not_dones_no_max = np.empty((capacity, 1), dtype=np.float32)
        self.window = window
        self.max_episode_len = max_episode_len

        self.idx = 0
        self.last_save = 0
        self.full = False

    def __len__(self):
        return self.capacity if self.full else self.idx

    def add(self, obs, action, reward, next_obs, done, done_no_max):
        np.copyto(self.obses[self.idx], obs)
        np.copyto(self.actions[self.idx], action)
        np.copyto(self.rewards[self.idx], reward)
        np.copyto(self.next_obses[self.idx], next_obs)
        np.copyto(self.not_dones[self.idx], not done)
        np.copyto(self.not_dones_no_max[self.idx], not done_no_max)

        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0
    
    def add_batch(self, obs, action, reward, next_obs, done, done_no_max):
        
        next_index = self.idx + self.window
        if next_index >= self.capacity:
            self.full = True
            maximum_index = self.capacity - self.idx
            np.copyto(self.obses[self.idx:self.capacity], obs[:maximum_index])
            np.copyto(self.actions[self.idx:self.capacity], action[:maximum_index])
            np.copyto(self.rewards[self.idx:self.capacity], reward[:maximum_index])
            np.copyto(self.next_obses[self.idx:self.capacity], next_obs[:maximum_index])
            np.copyto(self.not_dones[self.idx:self.capacity], done[:maximum_index] <= 0)
            np.copyto(self.not_dones_no_max[self.idx:self.capacity], done_no_max[:maximum_index] <= 0)
            remain = self.window - (maximum_index)
            if remain > 0:
                np.copyto(self.obses[0:remain], obs[maximum_index:])
                np.copyto(self.actions[0:remain], action[maximum_index:])
                np.copyto(self.rewards[0:remain], reward[maximum_index:])
                np.copyto(self.next_obses[0:remain], next_obs[maximum_index:])
                np.copyto(self.not_dones[0:remain], done[maximum_index:] <= 0)
                np.copyto(self.not_dones_no_max[0:remain], done_no_max[maximum_index:] <= 0)
            self.idx = remain
        else:
            np.copyto(self.obses[self.idx:next_index], obs)
            np.copyto(self.actions[self.idx:next_index], action)
            np.copyto(self.rewards[self.idx:next_index], reward)
            np.copyto(self.next_obses[self.idx:next_index], next_obs)
            np.copyto(self.not_dones[self.idx:next_index], done <= 0)
            np.copyto(self.not_dones_no_max[self.idx:next_index], done_no_max <= 0)
            self.idx = next_index
        
    def relabel_with_predictor(self, predictor):
        batch_size = 200
        total_iter = int(self.idx/batch_size)
        
        if self.idx > batch_size*total_iter:
            total_iter += 1
            
        for index in range(total_iter):
            last_index = (index+1)*batch_size
            if (index+1)*batch_size > self.idx:
                last_index = self.idx
                
            obses = self.obses[index*batch_size:last_index]
            actions = self.actions[index*batch_size:last_index]
            next_obses = self.next_obses[index*batch_size:last_index]
            inputs = np.concatenate([obses, actions], axis=-1)
            
            pred_reward = predictor.r_hat_batch(inputs)
            self.rewards[index*batch_size:last_index] = pred_reward
            
    def relabel_with_predictor_rune(self, predictor):
        batch_size = 200
        total_iter = int(self.idx/batch_size)
        
        if self.idx > batch_size*total_iter:
            total_iter += 1
            
        for index in range(total_iter):
            last_index = (index+1)*batch_size
            if (index+1)*batch_size > self.idx:
                last_index = self.idx
                
            obses = self.obses[index*batch_size:last_index]
            actions = self.actions[index*batch_size:last_index]
            next_obses = self.next_obses[index*batch_size:last_index]
            inputs = np.concatenate([obses, actions], axis=-1)
            
            pred_reward = predictor.r_hat_batch(inputs)
            pred_reward_std = predictor.r_hat_std_batch(inputs)
            self.rewards[index*batch_size:last_index] = pred_reward + pred_reward_std
         
    def sample(self, batch_size):
        idxs = np.random.randint(0,
                                 self.capacity if self.full else self.idx,
                                 size=batch_size)

        obses = torch.as_tensor(self.obses[idxs], device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_obses = torch.as_tensor(self.next_obses[idxs],
                                     device=self.device).float()
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)
        not_dones_no_max = torch.as_tensor(self.not_dones_no_max[idxs],
                                           device=self.device)
        
        return obses, actions, rewards, next_obses, not_dones, not_dones_no_max
    
    def sample_onpolicy(self, batch_size, size):
        idxs = np.random.randint(self.idx-size*self.max_episode_len, self.idx,
                                 size=batch_size)

        obses = torch.as_tensor(self.obses[idxs], device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_obses = torch.as_tensor(self.next_obses[idxs],
                                     device=self.device).float()
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)
        not_dones_no_max = torch.as_tensor(self.not_dones_no_max[idxs],
                                           device=self.device)

        return obses, actions, rewards, next_obses, not_dones, not_dones_no_max
    
    def sample_state_ent(self, batch_size):
        idxs = np.random.randint(0,
                                 self.capacity if self.full else self.idx,
                                 size=batch_size)

        obses = torch.as_tensor(self.obses[idxs], device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_obses = torch.as_tensor(self.next_obses[idxs],
                                     device=self.device).float()
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)
        not_dones_no_max = torch.as_tensor(self.not_dones_no_max[idxs],
                                           device=self.device)
        
        if self.full:
            full_obs = self.obses
        else:
            full_obs = self.obses[: self.idx]
        full_obs = torch.as_tensor(full_obs, device=self.device)
        
        return obses, full_obs, actions, rewards, next_obses, not_dones, not_dones_no_max  

class ReplayBuffer_QPA_randomR(object):
    """Buffer to store environment transitions."""
    def __init__(self, obs_shape, action_shape, capacity, device, window=1, max_episode_len=1000):
        self.capacity = capacity
        self.device = device

        # the proprioceptive obs is stored as float32, pixels obs as uint8
        obs_dtype = np.float32 if len(obs_shape) == 1 else np.uint8

        self.obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.next_obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.empty((capacity, *action_shape), dtype=np.float32)
        
        # self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.rewards_mean = np.empty((capacity, 1), dtype=np.float32)
        self.rewards_std = np.empty((capacity, 1), dtype=np.float32)
        
        self.not_dones = np.empty((capacity, 1), dtype=np.float32)
        self.not_dones_no_max = np.empty((capacity, 1), dtype=np.float32)
        self.window = window
        self.max_episode_len = max_episode_len

        self.idx = 0
        self.last_save = 0
        self.full = False

    def __len__(self):
        return self.capacity if self.full else self.idx

    def add(self, obs, action, reward_mean,reward_std, next_obs, done, done_no_max):
        np.copyto(self.obses[self.idx], obs)
        np.copyto(self.actions[self.idx], action)
        # np.copyto(self.rewards[self.idx], reward)
        np.copyto(self.rewards_mean[self.idx], reward_mean)
        np.copyto(self.rewards_std[self.idx], reward_std)
        
        np.copyto(self.next_obses[self.idx], next_obs)
        np.copyto(self.not_dones[self.idx], not done)
        np.copyto(self.not_dones_no_max[self.idx], not done_no_max)

        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0
    
    def add_batch(self, obs, action, reward, next_obs, done, done_no_max):
        
        next_index = self.idx + self.window
        if next_index >= self.capacity:
            self.full = True
            maximum_index = self.capacity - self.idx
            np.copyto(self.obses[self.idx:self.capacity], obs[:maximum_index])
            np.copyto(self.actions[self.idx:self.capacity], action[:maximum_index])
            np.copyto(self.rewards[self.idx:self.capacity], reward[:maximum_index])
            np.copyto(self.next_obses[self.idx:self.capacity], next_obs[:maximum_index])
            np.copyto(self.not_dones[self.idx:self.capacity], done[:maximum_index] <= 0)
            np.copyto(self.not_dones_no_max[self.idx:self.capacity], done_no_max[:maximum_index] <= 0)
            remain = self.window - (maximum_index)
            if remain > 0:
                np.copyto(self.obses[0:remain], obs[maximum_index:])
                np.copyto(self.actions[0:remain], action[maximum_index:])
                np.copyto(self.rewards[0:remain], reward[maximum_index:])
                np.copyto(self.next_obses[0:remain], next_obs[maximum_index:])
                np.copyto(self.not_dones[0:remain], done[maximum_index:] <= 0)
                np.copyto(self.not_dones_no_max[0:remain], done_no_max[maximum_index:] <= 0)
            self.idx = remain
        else:
            np.copyto(self.obses[self.idx:next_index], obs)
            np.copyto(self.actions[self.idx:next_index], action)
            np.copyto(self.rewards[self.idx:next_index], reward)
            np.copyto(self.next_obses[self.idx:next_index], next_obs)
            np.copyto(self.not_dones[self.idx:next_index], done <= 0)
            np.copyto(self.not_dones_no_max[self.idx:next_index], done_no_max <= 0)
            self.idx = next_index
        
    def relabel_with_predictor(self, predictor):
        batch_size = 200
        total_iter = int(self.idx/batch_size)
        
        if self.idx > batch_size*total_iter:
            total_iter += 1
            
        for index in range(total_iter):
            last_index = (index+1)*batch_size
            if (index+1)*batch_size > self.idx:
                last_index = self.idx
                
            obses = self.obses[index*batch_size:last_index]
            actions = self.actions[index*batch_size:last_index]
            next_obses = self.next_obses[index*batch_size:last_index]
            inputs = np.concatenate([obses, actions], axis=-1)
            
            r_hats = []
            for member in range(predictor.de):
                r_hats.append(predictor.r_hat_member(inputs, member=member).detach().cpu().numpy())
            r_hats = np.array(r_hats)
            
            predict_reward_mean=  np.mean(r_hats, axis=0)
            predict_reward_std = np.std(r_hats,axis=0)
            # pred_reward = predictor.r_hat_batch(inputs)
            # self.rewards[index*batch_size:last_index] = pred_reward
            self.rewards_mean[index*batch_size:last_index]=predict_reward_mean
            self.rewards_std[index*batch_size:last_index]=predict_reward_std
            
    def sample(self, batch_size):
        idxs = np.random.randint(0,
                                 self.capacity if self.full else self.idx,
                                 size=batch_size)

        obses = torch.as_tensor(self.obses[idxs], device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        #calculate reward numpy.random.randn
        rewards = torch.as_tensor(self.rewards_mean[idxs]+np.random.randn(*self.rewards_mean[idxs].shape).astype(np.float32)*(self.rewards_std[idxs]), device=self.device)
        # rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_obses = torch.as_tensor(self.next_obses[idxs],
                                     device=self.device).float()
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)
        not_dones_no_max = torch.as_tensor(self.not_dones_no_max[idxs],
                                           device=self.device)
        
        return obses, actions, rewards, next_obses, not_dones, not_dones_no_max
    
    def sample_onpolicy(self, batch_size, size):
        idxs = np.random.randint(self.idx-size*self.max_episode_len, self.idx,
                                 size=batch_size)

        obses = torch.as_tensor(self.obses[idxs], device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards_mean[idxs]+np.random.randn(*self.rewards_mean[idxs].shape).astype(np.float32)*(self.rewards_std[idxs]), device=self.device)

        # rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_obses = torch.as_tensor(self.next_obses[idxs],
                                     device=self.device).float()
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)
        not_dones_no_max = torch.as_tensor(self.not_dones_no_max[idxs],
                                           device=self.device)

        return obses, actions, rewards, next_obses, not_dones, not_dones_no_max
    
    def sample_state_ent(self, batch_size):
        idxs = np.random.randint(0,
                                 self.capacity if self.full else self.idx,
                                 size=batch_size)

        obses = torch.as_tensor(self.obses[idxs], device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards_mean[idxs]+0.0*(self.rewards_std[idxs]), device=self.device)

        # rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_obses = torch.as_tensor(self.next_obses[idxs],
                                     device=self.device).float()
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)
        not_dones_no_max = torch.as_tensor(self.not_dones_no_max[idxs],
                                           device=self.device)
        
        if self.full:
            full_obs = self.obses
        else:
            full_obs = self.obses[: self.idx]
        full_obs = torch.as_tensor(full_obs, device=self.device)
        
        return obses, full_obs, actions, rewards, next_obses, not_dones, not_dones_no_max  


  
class traj_ReplayBuffer(object):
    """Buffer to store environment transitions."""
    def __init__(self, obs_shape, action_shape, capacity,traj_len, device ,window=1):
        self.capacity = capacity
        self.device = device
        self.traj_len = traj_len
        self.k_num =30

        # the proprioceptive obs is stored as float32, pixels obs as uint8
        obs_dtype = np.float32 if len(obs_shape) == 1 else np.uint8

        self.obses = np.empty((capacity,traj_len, *obs_shape), dtype=obs_dtype)
        self.next_obses = np.empty((capacity, traj_len,*obs_shape), dtype=obs_dtype)
        self.actions = np.empty((capacity, traj_len,*action_shape), dtype=np.float32)
        self.rewards = np.empty((capacity,traj_len, 1), dtype=np.float32)
        self.not_dones = np.empty((capacity,traj_len, 1), dtype=np.float32)
        self.not_dones_no_max = np.empty((capacity, traj_len,1), dtype=np.float32)
        self.window = window
        
        self.obses_kbest = np.empty((self.k_num,traj_len, *obs_shape), dtype=obs_dtype)
        self.next_obses_kbest = np.empty((self.k_num, traj_len,*obs_shape), dtype=obs_dtype)
        self.actions_kbest = np.empty((self.k_num, traj_len,*action_shape), dtype=np.float32)
        self.rewards_kbest = np.empty((self.k_num,traj_len, 1), dtype=np.float32)
        self.not_dones_kbest = np.empty((self.k_num,traj_len, 1), dtype=np.float32)
        self.not_dones_no_max_kbest = np.empty((self.k_num, traj_len,1), dtype=np.float32)
        self.kbest_idx = 0
        self.kbest_full = False
        self.kbest_max = 0.0
        self.kbest_min = 0.0
        self.obses_kbest_tensor = torch.zeros((self.k_num,traj_len, *obs_shape),device=self.device).float()
        
        
        self.pref_dataidx_1 = np.empty((capacity,), dtype=np.int)
        self.pref_dataidx_2 = np.empty((capacity, ), dtype=np.int)
        self.pref_label = np.empty((capacity,), dtype=np.float32)
        self.global_best_idx = 0#None#np.empty((1), dtype=np.float32)
        self.local_best_idx = None #np.empty((1), dtype=np.float32)
        self.similarity = np.empty((capacity,), dtype=np.float32)
        
        self.obses_tensor = torch.zeros((capacity,traj_len, *obs_shape),device=self.device).float()
        
        self.perf_idx = 0
        

        self.idx = 0
        self.last_save = 0
        self.full = False

    def __len__(self):
        return self.capacity if self.full else self.idx

    def add_traj(self, traj):
        assert traj.idx == traj.capacity
        np.copyto(self.obses[self.idx], traj.obses)
        np.copyto(self.actions[self.idx], traj.actions)
        np.copyto(self.rewards[self.idx], traj.rewards)
        np.copyto(self.next_obses[self.idx], traj.next_obses)
        np.copyto(self.not_dones[self.idx],  traj.not_dones)
        np.copyto(self.not_dones_no_max[self.idx], traj.not_dones_no_max)
        
        self.obses_tensor[self.idx] = torch.FloatTensor(traj.obses).to(self.device)

        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0
        
        if not self.kbest_full:
            np.copyto(self.obses_kbest[self.kbest_idx], traj.obses)
            np.copyto(self.actions_kbest[self.kbest_idx], traj.actions)
            np.copyto(self.rewards_kbest[self.kbest_idx], traj.rewards)
            np.copyto(self.next_obses_kbest[self.kbest_idx], traj.next_obses)
            np.copyto(self.not_dones_kbest[self.kbest_idx],  traj.not_dones)
            np.copyto(self.not_dones_no_max_kbest[self.kbest_idx], traj.not_dones_no_max)
            self.kbest_idx = (self.kbest_idx+1)%self.k_num
            self.kbest_full = self.kbest_full or self.kbest_idx==0
            
            self.obses_kbest_tensor[self.kbest_idx] = torch.FloatTensor(traj.obses).to(self.device)
        else:
            current_tarjR = traj.rewards.sum()
            min_save_trajR = self.rewards_kbest.sum(-1).sum(-1).min()
            if current_tarjR>min_save_trajR:
                minid =  self.rewards_kbest.sum(-1).sum(-1).argmin()
                np.copyto(self.obses_kbest[minid], traj.obses)
                np.copyto(self.actions_kbest[minid], traj.actions)
                np.copyto(self.rewards_kbest[minid], traj.rewards)
                np.copyto(self.next_obses_kbest[minid], traj.next_obses)
                np.copyto(self.not_dones_kbest[minid],  traj.not_dones)
                np.copyto(self.not_dones_no_max_kbest[minid], traj.not_dones_no_max)
                
                self.obses_kbest_tensor[minid] = torch.FloatTensor(traj.obses).to(self.device)
        self.kbest_max,self.kbest_min = self.rewards_kbest.sum(-1).sum(-1).max(),\
            self.rewards_kbest.sum(-1).sum(-1).min()
        
    
    def sample(self, batch_size):
        idxs = np.random.randint(0,
                                 self.capacity if self.full else self.idx,
                                 size=batch_size)

        obses = torch.as_tensor(self.obses[idxs], device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_obses = torch.as_tensor(self.next_obses[idxs],
                                     device=self.device).float()
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)
        not_dones_no_max = torch.as_tensor(self.not_dones_no_max[idxs],
                                           device=self.device)

        return obses, actions, rewards, next_obses, not_dones, not_dones_no_max
    
    def sample_state_ent(self, batch_size):
        idxs = np.random.randint(0,
                                 self.capacity if self.full else self.idx,
                                 size=batch_size)

        obses = torch.as_tensor(self.obses[idxs], device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_obses = torch.as_tensor(self.next_obses[idxs],
                                     device=self.device).float()
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)
        not_dones_no_max = torch.as_tensor(self.not_dones_no_max[idxs],
                                           device=self.device)
        
        if self.full:
            full_obs = self.obses
        else:
            full_obs = self.obses[: self.idx]
        full_obs = torch.as_tensor(full_obs, device=self.device)
        
        return obses, full_obs, actions, rewards, next_obses, not_dones, not_dones_no_max

    def generate_pref_label(self,local_number):
        # idxs need to compare self.idx-local_number+1,self.idx-1
        for i in range(self.idx-local_number+1,self.idx):
            #begain
            if not self.local_best_idx:
                self.local_best_idx=i
                
            R_label = (self.rewards[self.local_best_idx].sum() <  self.rewards[i+1].sum()).astype(float)\
                + 0.5* (self.rewards[self.local_best_idx].sum() ==  self.rewards[i+1].sum()).astype(float)
            
            self.pref_dataidx_1[self.perf_idx] = self.local_best_idx
            self.pref_dataidx_2[self.perf_idx] = i+1
            self.pref_label[self.perf_idx]= R_label
            
            self.perf_idx+=1
            assert self.perf_idx<=self.capacity, print('self.perf_idx > self.capacity')
        
        R_label = (self.rewards[self.local_best_idx].sum() <  self.rewards[self.global_best_idx].sum()).astype(float)\
            + 0.5* (self.rewards[self.local_best_idx].sum() ==  self.rewards[self.global_best_idx].sum()).astype(float)
        
        self.pref_dataidx_1[self.perf_idx] = self.local_best_idx
        self.pref_dataidx_2[self.perf_idx] = self.global_best_idx
        self.pref_label[self.perf_idx]= R_label
        
        if R_label==0:
            self.global_best_idx = self.local_best_idx
        
        self.perf_idx+=1
        assert self.perf_idx<=self.capacity, print('self.perf_idx > self.capacity')
        
    def get_pref_data(self,batch_size,method_name=None):
        #random sample a state in the recent traj
        if not method_name or method_name=='uniform':
            segment_len = 8
            col_index1 = np.random.randint(0, self.traj_len, segment_len)
            col_index2 = np.random.randint(0, self.traj_len, segment_len)
            
            traj_size = self.idx if not self.full else self.capacity
            select_idxs1 = np.random.randint(0, traj_size, batch_size)
            select_idxs2 = np.random.randint(0, traj_size, batch_size)
            
            R_label = (self.rewards[select_idxs1].sum(-1).sum(-1) <  self.rewards[select_idxs2].sum(-1).sum(-1)).astype(float)\
                + 0.5* (self.rewards[select_idxs1].sum(-1).sum(-1) ==  self.rewards[select_idxs2].sum(-1).sum(-1)).astype(float)
        
            # select_idxs = np.random.randint(0,self.perf_idx,batch_size)
            return {
                'obs_1': self.obses[select_idxs1][::,col_index1,::],
                'obs_2': self.obses[select_idxs2][::,col_index2,::],
                'action_1': self.actions[select_idxs1][::,col_index1,::],
                'action_2':self.actions[select_idxs2][::,col_index2,::],
                'obs_next_1': self.next_obses[select_idxs1][::,col_index1,::],
                'obs_next_2': self.next_obses[select_idxs2][::,col_index2,::],
                'not_done_1': self.not_dones[select_idxs1][::,col_index1,::],
                'not_done_2': self.not_dones[select_idxs2][::,col_index2,::],
                'label':R_label #self.pref_label[select_idxs],
            }
            
        elif method_name=='savemax':
            segment_len = 8
            col_index1 = np.random.randint(0, self.traj_len, segment_len)
            col_index2 = np.random.randint(0, self.traj_len, segment_len)
            traj_size = self.idx if not self.full else self.capacity
            select_idxs1 = np.random.randint(0, traj_size, batch_size)
            select_idxs2 = np.random.randint(0, self.k_num, batch_size)
            
            return {
                'obs_1': self.obses[select_idxs1][::,col_index1,::],
                'obs_2': self.obses_kbest[select_idxs2][::,col_index2,::],
                'action_1': self.actions[select_idxs1][::,col_index1,::],
                'action_2':self.actions_kbest[select_idxs2][::,col_index2,::],
                'label': np.ones(batch_size) #self.pref_label[select_idxs],
            }
            
        elif method_name=='simobs_kbest':
            # pass
            segment_len = 32
            discount = 0.99
            
            ktop_size = self.k_num if self.kbest_full else self.kbest_idx
            
            with torch.no_grad():
                #comapre data 1 use the recent traj data
                # sub_data_idxs = np.random.randint(0,self.idx-1,50)
                # sub_data = self.obses_tensor[sub_data_idxs,::,::]
                
                # select the head of traj form history
                select_idxs = np.random.randint(0,self.idx*(self.traj_len-segment_len),batch_size)#).to(self.device)
                select_rolws = select_idxs // (self.traj_len-segment_len)
                select_cols = select_idxs % (self.traj_len-segment_len)
                
                seleted_obs_head = torch.FloatTensor(self.obses[select_rolws, select_cols,::]).to(self.device)#batch * obs_dim
                seleted_obs_expand = seleted_obs_head.unsqueeze(1).unsqueeze(2)
                
                distances =  torch.sum((seleted_obs_expand - self.obses_kbest_tensor[:ktop_size,:self.traj_len-segment_len,::]) ** 2, dim=-1)# 16 10 traj
                min_distances, min_indices = torch.min(distances.view(batch_size, -1), dim=-1)
                
                # the obses_kbest
                roiws = min_indices // (self.traj_len-segment_len)
                cols = min_indices % (self.traj_len-segment_len)
                
                rows1 = select_rolws.astype(int)
                cols1 = select_cols.astype(int)
                
                rows2 = roiws.detach().cpu().numpy()
                cols2 = cols.detach().cpu().numpy()
                
                
                #generate discount mask
                range_matrix = torch.arange(self.traj_len).expand(batch_size,self.traj_len).to(self.device)
                discount_mask1 =  (range_matrix>= torch.IntTensor(cols1).to(self.device).expand(self.traj_len,batch_size).T).float()
                r1 = torch.einsum('bti,bt->b',torch.FloatTensor(self.rewards[rows1]).to(self.device),discount*discount_mask1)
                
                # range_matriz2 = torch.arange(self.traj_len).expand(batch_size,self.traj_len).unsqueeze(-1).to(self.device)
                discount_mask2 =  (range_matrix>= torch.IntTensor(cols2).to(self.device).expand(self.traj_len,batch_size).T).float()
                # (range_matrix>= cols.expand(self.traj_len,batch_size).T).float()
                r2 = torch.einsum('bti,bt->b',torch.FloatTensor(self.rewards_kbest[rows2]).to(self.device),discount*discount_mask2)
                
                # print(r1>r2)
                R_label = ((r1<r2)+0.5*(r1==r2)).cpu().numpy()
                # [(self.rewards[rows[i],cols[i]:,::]*np.ones_like(self.rewards[rows[i],cols[i]:,::])*0.99).sum() for i in range(batch_size)]
                
                time_index = np.array([list(range(i*self.traj_len,
                                            i*self.traj_len+segment_len)) for i in range(batch_size)])
                time_index_1 = time_index+cols1.reshape(-1,1)
                time_index_2 = time_index+cols2.reshape(-1,1)

                
            return {
            'obs_1': np.take(self.obses[rows1].reshape(-1,self.obses.shape[-1]),\
                time_index_1, axis=0),
            'obs_2': np.take(self.obses_kbest[rows2].reshape(-1,self.obses.shape[-1]),\
                time_index_2,axis=0),
            'action_1': np.take(self.actions[rows1].reshape(-1,self.actions.shape[-1]), \
                time_index_1, axis=0),
            'action_2':np.take(self.actions_kbest[rows2].reshape(-1,self.actions.shape[-1]),\
                time_index_2,axis=0),
            'label':R_label 
            }

            
        elif method_name=='simobs':
            # pass
            segment_len = 5
            discount = 0.99
            
            with torch.no_grad():
                #comapre data 1 use the recent traj data
                sub_data_idxs = np.random.randint(0,self.idx-1,50)
                sub_data = self.obses_tensor[sub_data_idxs,::,::]
                
                select_idxs = np.random.randint(0,self.traj_len-segment_len,batch_size)#).to(self.device)
                seleted_obs = torch.FloatTensor(self.obses[self.idx-1,select_idxs,::]).to(self.device)#batch * obs_dim
                seleted_obs_expand = seleted_obs.unsqueeze(1).unsqueeze(2)
                distances =  torch.sum((seleted_obs_expand - sub_data[::,:self.traj_len-segment_len,::]) ** 2, dim=-1)# 16 10 traj
                min_distances, min_indices = torch.min(distances.view(batch_size, -1), dim=-1)
                rows = min_indices // (self.traj_len-segment_len)
                cols = min_indices % (self.traj_len-segment_len)
                
                # R_label = torch.zeros(batch_size).to(self.device)
                rows1 = (self.idx-1)*np.ones(batch_size).astype(int)
                rows2  = sub_data_idxs[rows.detach().cpu().numpy()]
                
                
                #generate discount mask
                range_matrix = torch.arange(self.traj_len).expand(batch_size,self.traj_len).to(self.device)
                discount_mask1 =  (range_matrix>= torch.IntTensor(select_idxs).to(self.device).expand(self.traj_len,batch_size).T).float()
                r1 = torch.einsum('bti,bt->b',torch.FloatTensor(self.rewards[rows1]).to(self.device),discount*discount_mask1)
                
                # range_matriz2 = torch.arange(self.traj_len).expand(batch_size,self.traj_len).unsqueeze(-1).to(self.device)
                discount_mask2 =  (range_matrix>= cols.expand(self.traj_len,batch_size).T).float()
                r2 = torch.einsum('bti,bt->b',torch.FloatTensor(self.rewards[rows2]).to(self.device),discount*discount_mask2)
                
                # print(r1>r2)
                R_label = ((r1<r2)+0.5*(r1==r2)).cpu().numpy()
                # [(self.rewards[rows[i],cols[i]:,::]*np.ones_like(self.rewards[rows[i],cols[i]:,::])*0.99).sum() for i in range(batch_size)]
                
                time_index = np.array([list(range(i*self.traj_len,
                                            i*self.traj_len+segment_len)) for i in range(batch_size)])
                time_index_1 = time_index+select_idxs.reshape(-1,1)
                time_index_2 = time_index+cols.cpu().numpy().reshape(-1,1)

                
            return {
            'obs_1': np.take(self.obses[rows1].reshape(-1,self.obses.shape[-1]),\
                time_index_1, axis=0),
            'obs_2': np.take(self.obses[rows2].reshape(-1,self.obses.shape[-1]),\
                time_index_2,axis=0),
            'action_1': np.take(self.actions[rows1].reshape(-1,self.actions.shape[-1]), \
                time_index_1, axis=0),
            'action_2':np.take(self.actions[rows2].reshape(-1,self.actions.shape[-1]),\
                time_index_2,axis=0),
            'label':R_label #self.pref_label[select_idxs],
            }

    def clear_data(self):
        self.idx=0
        
    def __len__(self):
        return self.idx
                      
class trajectory(object):
    def __init__(self,obs_shape,action_shape,traj_len) -> None:
        super().__init__()
        obs_dtype = np.float32 if len(obs_shape) == 1 else np.uint8
        self.obses = np.empty((traj_len, *obs_shape), dtype=obs_dtype)
        self.next_obses = np.empty((traj_len,*obs_shape), dtype=obs_dtype)
        self.actions = np.empty(( traj_len,*action_shape), dtype=np.float32)
        self.rewards = np.empty((traj_len, 1), dtype=np.float32)
        self.not_dones = np.empty((traj_len, 1), dtype=np.float32)
        self.not_dones_no_max = np.empty((traj_len,1), dtype=np.float32)
        self.capacity = traj_len
        self.idx = 0
        
    def add(self, obs, action, reward, next_obs, done, done_no_max):
        np.copyto(self.obses[self.idx], obs)
        np.copyto(self.actions[self.idx], action)
        np.copyto(self.rewards[self.idx], reward)
        np.copyto(self.next_obses[self.idx], next_obs)
        np.copyto(self.not_dones[self.idx], not done)
        np.copyto(self.not_dones_no_max[self.idx], not done_no_max)
        
        self.idx = (self.idx + 1) #% self.capacity
        if self.idx == self.capacity:
            pass
        assert self.idx<=self.capacity
        
    def cls(self):
        # self.obses = np.empty((traj_len, *obs_shape), dtype=obs_dtype)
        # self.next_obses = np.empty((traj_len,*obs_shape), dtype=obs_dtype)
        # self.actions = np.empty(( traj_len,*action_shape), dtype=np.float32)
        # self.rewards = np.empty((traj_len, 1), dtype=np.float32)
        # self.not_dones = np.empty((traj_len, 1), dtype=np.float32)
        # self.not_dones_no_max = np.empty((traj_len,1), dtype=np.float32)
        self.idx = 0
        