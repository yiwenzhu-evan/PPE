#!/usr/bin/env python3
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import math
import os
import sys
import time
import pickle as pkl
import tqdm
import agent

from logger import Logger
from replay_buffer import ReplayBuffer, ReplayBuffer_QPA
from reward_model import *
from collections import deque

import utils
import hydra
import os
from agent.actor import SquashedNormal
# torch.set_num_threads(1)
current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
# torch.set_num_threads(1)#this is the key to set the process in only one PID

class Workspace(object):
    def __init__(self, cfg):
        self.work_dir = os.getcwd()
        print(f'workspace: {self.work_dir}')

        
        self.logger = Logger(
            self.work_dir,
            save_tb=cfg.log_save_tb,
            log_frequency=cfg.log_frequency,
            agent=cfg.agent.name)

        utils.set_seed_everywhere(cfg.seed)
        self.device = torch.device(cfg.device)
        self.log_success = False
        
        # make env
        if 'metaworld' in cfg.env:
            self.env = utils.make_metaworld_env(cfg)
            self.log_success = True
            self.env.seed(cfg.seed)
            # need to set seed here
            self.env.action_space.seed(cfg.seed)
            self.env.observation_space.seed(cfg.seed)
            self.env.goal_space.seed(cfg.seed)
        else:
            self.env = utils.make_env(cfg)
        
        self.env.action_space.seed(cfg.seed)
        
        cfg.agent.params.obs_dim = self.env.observation_space.shape[0]
        cfg.agent.params.action_dim = self.env.action_space.shape[0]
        cfg.agent.params.action_range = [
            float(self.env.action_space.low.min()),
            float(self.env.action_space.high.max())
        ]
        self.agent = hydra.utils.instantiate(cfg.agent)

       
        
        # for logging
        self.total_feedback = 0
        self.labeled_feedback = 0
        self.step = 0
        #
        self.replay_buffer = ReplayBuffer_QPA(
            self.env.observation_space.shape,
            self.env.action_space.shape,
            int(cfg.replay_buffer_capacity),
            self.device,
            max_episode_len=self.env._max_episode_steps)
        # instantiating the reward model
        
        self.reward_model = RewardModel_QPA_morse(
            self.env.observation_space.shape[0],
            self.env.action_space.shape[0],
            device=cfg.device,
            ensemble_size=cfg.ensemble_size,
            size_segment=cfg.segment,
            max_size=cfg.max_reward_buffer_size,
            activation=cfg.activation, 
            lr=cfg.reward_lr,
            mb_size=cfg.reward_batch, 
            large_batch=cfg.large_batch, 
            label_margin=cfg.label_margin, 
            teacher_beta=cfg.teacher_beta, 
            teacher_gamma=cfg.teacher_gamma, 
            teacher_eps_mistake=cfg.teacher_eps_mistake, 
            teacher_eps_skip=cfg.teacher_eps_skip, 
            teacher_eps_equal=cfg.teacher_eps_equal,
            data_aug_ratio=cfg.data_aug_ratio,
            k_lambda=cfg.k_lambda,
            morse_expand_num = cfg.morse_expand_num,
            )
        
        
        global current_dir
        self.current_dir =  current_dir#os.path.dirname(current_file_path)
        print(self.current_dir)
        self.cfg = cfg

# 获取当前文件的目录
       
        
    def evaluate(self):
        average_episode_reward = 0
        average_true_episode_reward = 0
        success_rate = 0
        
        for episode in range(self.cfg.num_eval_episodes):
            obs = self.env.reset()
            self.agent.reset()
            done = False
            episode_reward = 0
            true_episode_reward = 0
            if self.log_success:
                episode_success = 0

            while not done:
                with utils.eval_mode(self.agent):
                    action = self.agent.act(obs, sample=False)
                obs, reward, done, extra = self.env.step(action)
                
                episode_reward += reward
                true_episode_reward += reward
                if self.log_success:
                    episode_success = max(episode_success, extra['success'])
                
            average_episode_reward += episode_reward
            average_true_episode_reward += true_episode_reward
            if self.log_success:
                success_rate += episode_success
            
        average_episode_reward /= self.cfg.num_eval_episodes
        average_true_episode_reward /= self.cfg.num_eval_episodes
        if self.log_success:
            success_rate /= self.cfg.num_eval_episodes
            success_rate *= 100.0
        
        self.logger.log('eval/episode_reward', average_episode_reward,
                        self.step)
        self.logger.log('eval/true_episode_reward', average_true_episode_reward,
                        self.step)
        if self.log_success:
            self.logger.log('eval/success_rate', success_rate,
                    self.step)
            self.logger.log('train/true_episode_success', success_rate,
                        self.step)
        self.logger.dump(self.step)
    
    def learn_reward(self, first_flag=0):
                
        # get feedbacks
        labeled_queries, noisy_queries = 0, 0
        if first_flag == 1:
            # if it is first time to get feedback, need to use random sampling
            labeled_queries = self.reward_model.uniform_sampling()#self.reward_model.uniform_sampling()
        else:
            if self.cfg.feed_type == 0:
                labeled_queries = self.reward_model.uniform_sampling()
            elif self.cfg.feed_type == 1:
                labeled_queries = self.reward_model.disagreement_sampling()
            elif self.cfg.feed_type == 2:
                labeled_queries = self.reward_model.entropy_sampling()
            elif self.cfg.feed_type == 3:
                labeled_queries = self.reward_model.kcenter_sampling()
            elif self.cfg.feed_type == 4:
                labeled_queries = self.reward_model.kcenter_disagree_sampling()
            elif self.cfg.feed_type == 5:
                labeled_queries = self.reward_model.kcenter_entropy_sampling()
            elif self.cfg.feed_type == 6:#new here
                labeled_queries = self.reward_model.ood_sampling()
            elif self.cfg.feed_type == 7:#new here
                labeled_queries = self.reward_model.oodnoexp_sampling()
            elif self.cfg.feed_type==8:
                labeled_queries = self.reward_model.oodnoexp_sampling_halfhalf(self.cfg.mdq_rate)
            elif self.cfg.feed_type==9:
                labeled_queries = self.reward_model.oodnoexp_subsampling_halfhalf()
            elif self.cfg.feed_type==10:
                labeled_queries = self.reward_model.oodnoexp_mix_subsampling_halfhalf()
            elif self.cfg.feed_type==11:
                labeled_queries = self.reward_model.oodnoexp_mix_sampling_halfhalf()
            
            else:
                raise NotImplementedError
        
        self.total_feedback += self.reward_model.mb_size
        self.labeled_feedback += labeled_queries
        
        train_acc = 0
        if self.labeled_feedback > 0:
            # update reward
            if 'metaworld' in self.cfg.env:
                for _ in range(self.cfg.reward_update):
                    train_acc, reward_loss = self.reward_model.train_reward()
                    total_acc = np.mean(train_acc)
                    if total_acc > 0.97:
                        break;
            else:
                num_iters = int(np.ceil(self.cfg.reward_update*self.labeled_feedback/self.reward_model.train_batch_size))
                train_acc, reward_loss = self.reward_model.train_reward_iter(num_iters)
                total_acc = np.mean(train_acc)
                
            for _ in range(200):
                # remember_seed = np.random.get_state()[1][0]
                discriminator_acc,discriminator_loss = self.reward_model.train_discriminator()
                discriminator_acc = np.mean(discriminator_acc)
                # np.random.seed(remember_seed)
        print("Reward function is updated!! ACC: " + str(total_acc))
        print("Discriminator function is updated!! ACC: " + str(discriminator_acc))
    
    def metric_eval(self,eval_obs,eval_action): # need numpy input
        # clip_action = np.clip(eval_action,a_min=self.agent.action_range[0]+1e-6,a_max=self.agent.action_range[1]-1e-6)
        # per_tanh_action = 0.5 * (np.log1p(clip_action) - np.log1p(-clip_action))
        with torch.no_grad():
            temp_inputs = np.concatenate([eval_obs,eval_action],axis=0)# sa
            ans = 1.0-self.reward_model.discriminate_sainpd(temp_inputs)
            ac_model_metric = min(ans)
            return ac_model_metric
    
    def disturb_action(self,obs):
        max_select_num = 1
        action_candidate_list = []
        metric_list = []
        action_candidate1 = self.agent.act(obs, sample=True)
        metric_list.append(self.metric_eval(obs,action_candidate1))
        action_candidate_list.append(action_candidate1)
        
        ##explore mode
        #s_1: discrimiate if this (s,a) belongs to the preference data
        if self.step > (self.cfg.num_seed_steps + self.cfg.num_unsup_steps):
        
            # eval the uncertainty of actioncan_1               
            if metric_list[0] >self.cfg.discrimiator_sensitivity: # not in preference data
                pass
            else:
                with torch.no_grad():
                    delta_kl = self.cfg.kl_threshold#1.0
                                        
                    temp_obs = torch.FloatTensor(obs).to(self.device)
                    
                    temp_obs = temp_obs.unsqueeze(0)
                    
                    dist = self.agent.actor(temp_obs)
                    
                    pre_tanh_mu_T = dist.loc#.squeeze(0).cpu().numpy()
                    std_T = (dist.scale)
                    
                #here decide which direction to explore
                # use ensemble nn to estimate uncertainty
                pre_tanh_mu_T.requires_grad_()
                
                tanh_mu_T = torch.tanh(pre_tanh_mu_T)
                args = torch.cat([temp_obs,tanh_mu_T],dim = -1)# (k,)
                
                f_is = []
            
                for m in range(self.reward_model.de):
                    f_is+=[1.0-RBFKernal(self.reward_model.discriminator[m](args),pre_tanh_mu_T,k_lambda=self.cfg.k_lambda,log_flag=False)]
                fs = torch.cat(f_is,dim=0)#n dim
                uncertainty = fs.sum()

                grad = torch.autograd.grad(uncertainty, pre_tanh_mu_T)
                with torch.no_grad():
                    grad = grad[0]
                
                    Sigma_T = torch.pow(std_T, 2)
                    
                    denom = torch.sqrt(torch.sum(torch.mul(torch.pow(grad, 2), Sigma_T))) + 10e-6
                    
                    mu_opt = pre_tanh_mu_T+ math.sqrt(2.0 * delta_kl) * torch.mul(Sigma_T, grad) / denom
                    
                    dist = SquashedNormal(mu_opt, std_T)
                    
                    ac_model_metric_l=0.0
                    count = 0
                    # while not ac_model_metric_l == max(metric_list):
                    for temp_index in range(max_select_num):
                        ac = dist.sample()
                        ac = ac.clamp(*self.agent.action_range)
                        
                        action_candidate_new =  utils.to_np(ac[0])
                        
                        ac_model_metric_l = self.metric_eval(obs,action_candidate_new)
                        
                        metric_list.append(ac_model_metric_l)
                        action_candidate_list.append(action_candidate_new)
                    
        else:
            return action_candidate1,metric_list[0]
        max_uncertainty_index = np.argmax(metric_list)
        return action_candidate_list[max_uncertainty_index], metric_list[max_uncertainty_index]
            
    def run(self):
        episode, episode_reward, done = 0, 0, True
        if self.log_success:
            episode_success = 0
        true_episode_reward = 0
        
        # store train returns of recent 10 episodes
        avg_train_true_return = deque([], maxlen=10) 
        
        start_time = time.time()

        interact_count = 0
        # with tqdm(total=self.cfg.num_train_steps) as pbar:       pbar.update(1)
        while self.step < self.cfg.num_train_steps:
            if done:
                # evaluate agent periodically
                if self.step > 0 :
                    if self.step % self.cfg.eval_frequency == 0:
                        self.logger.log('eval/episode', episode, self.step)
                        self.evaluate()
                    else:
                        self.logger.log('train/duration', time.time() - start_time, self.step)
                        start_time = time.time()
                        self.logger.dump(
                        self.step, save=(self.step > self.cfg.num_seed_steps))
                
                self.logger.log('train/episode_reward', episode_reward, self.step)
                self.logger.log('train/true_episode_reward', true_episode_reward, self.step)
                self.logger.log('train/total_feedback', self.total_feedback, self.step)
                self.logger.log('train/labeled_feedback', self.labeled_feedback, self.step)
                
                if self.log_success:
                    self.logger.log('train/episode_success', episode_success,
                        self.step)
                    self.logger.log('train/true_episode_success', episode_success,
                        self.step)
                
                obs = self.env.reset()
                self.agent.reset()
                done = False
                episode_reward = 0
                avg_train_true_return.append(true_episode_reward)
                true_episode_reward = 0
                if self.log_success:
                    episode_success = 0
                episode_step = 0
                episode += 1

                self.logger.log('train/episode', episode, self.step)
                        
            # sample action for data collection
            if self.step < self.cfg.num_seed_steps:
                action = self.env.action_space.sample()
                morse_metric = 1.0# uncertainty max
            else:
                with utils.eval_mode(self.agent):
                    if self.total_feedback < self.cfg.max_feedback:
                        action, morse_metric = self.disturb_action(obs)    
                    else:
                        action = self.agent.act(obs, sample=True)  
                        morse_metric=0.0         
            # run training update                
            if self.step == (self.cfg.num_seed_steps + self.cfg.num_unsup_steps):
                # update schedule
                if self.cfg.reward_schedule == 1:
                    frac = (self.cfg.num_train_steps-self.step) / self.cfg.num_train_steps
                    if frac == 0:
                        frac = 0.01
                elif self.cfg.reward_schedule == 2:
                    frac = self.cfg.num_train_steps / (self.cfg.num_train_steps-self.step +1)
                else:
                    frac = 1
                self.reward_model.change_batch(frac)
                
                # update margin --> not necessary / will be updated soon
                new_margin = np.mean(avg_train_true_return) * (self.cfg.segment / self.env._max_episode_steps)
                self.reward_model.set_teacher_thres_skip(new_margin)
                self.reward_model.set_teacher_thres_equal(new_margin)
                
                # first learn reward
                self.learn_reward(first_flag=1)
                
                # relabel buffer
                self.replay_buffer.relabel_with_predictor(self.reward_model)
                self.reward_model.relabel_with_morse()
                
                # reset Q due to unsuperivsed exploration
                self.agent.reset_critic()
                
                # update agent
                self.agent.update_after_reset(
                    self.replay_buffer, self.logger, self.step, 
                    gradient_update=self.cfg.reset_update, 
                    policy_update=True)
                
                # reset interact_count
                interact_count = 0
            elif self.step > self.cfg.num_seed_steps + self.cfg.num_unsup_steps:
                # update reward function
                if self.total_feedback < self.cfg.max_feedback:
                    if interact_count == self.cfg.num_interact:
                        # update schedule
                        if self.cfg.reward_schedule == 1:
                            frac = (self.cfg.num_train_steps-self.step) / self.cfg.num_train_steps
                            if frac == 0:
                                frac = 0.01
                        elif self.cfg.reward_schedule == 2:
                            frac = self.cfg.num_train_steps / (self.cfg.num_train_steps-self.step +1)
                        else:
                            frac = 1
                        self.reward_model.change_batch(frac)
                        
                        # update margin --> not necessary / will be updated soon
                        new_margin = np.mean(avg_train_true_return) * (self.cfg.segment / self.env._max_episode_steps)
                        self.reward_model.set_teacher_thres_skip(new_margin * self.cfg.teacher_eps_skip)
                        self.reward_model.set_teacher_thres_equal(new_margin * self.cfg.teacher_eps_equal)
                        
                        # corner case: new total feed > max feed
                        if self.reward_model.mb_size + self.total_feedback > self.cfg.max_feedback:
                            self.reward_model.set_batch(self.cfg.max_feedback - self.total_feedback)
                            
                        self.learn_reward()
                        self.replay_buffer.relabel_with_predictor(self.reward_model)
                        self.reward_model.relabel_with_morse()
                        interact_count = 0
                        
                if (self.total_feedback < self.cfg.max_feedback):
                    size = min(self.cfg.max_reward_buffer_size, len(self.reward_model.inputs)-1)
                    self.agent.update_onpolicy_sample(self.replay_buffer, self.logger, self.step, size, 1, self.cfg.her_ratio)
                else:
                    self.agent.update(self.replay_buffer,self.logger, self.step, 1)
                # self.agent.update(self.replay_buffer, self.logger, self.step, 1)
                
            # unsupervised exploration
            elif self.step > self.cfg.num_seed_steps:

                self.agent.update_state_ent(self.replay_buffer, self.logger, self.step, 
                                            gradient_update=1, K=self.cfg.topK)
                
            next_obs, reward, done, extra = self.env.step(action)
            reward_hat = self.reward_model.r_hat(np.concatenate([obs, action], axis=-1))

            # allow infinite bootstrap
            done = float(done)
            done_no_max = 0 if episode_step + 1 == self.env._max_episode_steps else done
            episode_reward += reward_hat
            true_episode_reward += reward
            
            if self.log_success:
                episode_success = max(episode_success, extra['success'])
                
            # adding data to the reward training data
            self.reward_model.add_data(obs, action, reward, done,morse_metric)
            self.replay_buffer.add(
                obs, action, reward_hat, 
                next_obs, done, done_no_max)

            obs = next_obs
            episode_step += 1
            self.step += 1
            interact_count += 1
     

        self.agent.save(self.work_dir, self.step)
        self.reward_model.save(self.work_dir, self.step)
        if self.cfg.save_data:
            self.reward_model.save_data(self.current_dir+'/data/{}'.format(self.cfg.env),self.step)
        
@hydra.main(config_path='config/trian_QPA_explore_morse.yaml', strict=True)
def main(cfg):
    workspace = Workspace(cfg)
    workspace.run()

if __name__ == '__main__':
    main()