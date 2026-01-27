from torch.utils.tensorboard import SummaryWriter
from collections import defaultdict
import json
import os
import csv
import shutil
import torch
import numpy as np
from termcolor import colored

COMMON_TRAIN_FORMAT = [
    ('episode', 'E', 'int'),
    ('step', 'S', 'int'),
    ('episode_reward', 'R', 'float'),
    ('true_episode_reward', 'TR', 'float'), 
    ('total_feedback', 'TF', 'int'),
    ('labeled_feedback', 'LR', 'int'),
    ('noisy_feedback', 'NR', 'int'),
    ('duration', 'D', 'time'),
    ('total_duration', 'TD', 'time'),
    ('rho_r', 'RHO_R', 'float'),
    ('rho_epr', 'RHO_EPR', 'float'),
    
    ('npd_maxlog_mean','NMAX_MEAN','float'),
    ('npd_maxlog_min','NMAX_MIN','float'),
    ('npd_maxlog_max','NMAX_MAX','float'),
    
    ('npd_minlog_mean','NMIN_MEAN','float'),
    ('npd_minlog_min','NMIN_MIN','float'),
    ('npd_minlog_max','NMIN_MAX','float'),
    
    ('apd_maxlog_mean','AMAX_MEAN','float'),
    ('apd_maxlog_min','AMAX_MIN','float'),
    ('apd_maxlog_max','AMAX_MAX','float'),
    
    ('apd_minlog_mean','AMIN_MEAN','float'),
    ('apd_minlog_min','AMIN_MIN','float'),
    ('apd_minlog_max','AMIN_MAX','float'),
    
]

# self.logger.log('train/npd_maxlog_mean', 0.0, self.step)
#                     self.logger.log('train/npd_maxlog_min', 0.0, self.step)
#                     self.logger.log('train/npd_maxlog_max', 0.0, self.step)
                    
#                     self.logger.log('train/npd_minlog_mean', 0.0, self.step)
#                     self.logger.log('train/npd_minlog_min', 0.0, self.step)
#                     self.logger.log('train/npd_minlog_max', 0.0, self.step)
                    
#                     self.logger.log('train/apd_maxlog_mean', 0.0, self.step)
#                     self.logger.log('train/apd_maxlog_min', 0.0, self.step)
#                     self.logger.log('train/apd_maxlog_max', 0.0, self.step)
                    
#                     self.logger.log('train/apd_minlog_mean', 0.0, self.step)
#                     self.logger.log('train/apd_minlog_min', 0.0, self.step)
#                     self.logger.log('train/apd_minlog_max', 0.0, self.step)

COMMON_EVAL_FORMAT = [
    ('episode', 'E', 'int'),
    ('step', 'S', 'int'),
    ('episode_reward', 'R', 'float'),
    ('true_episode_reward', 'TR', 'float'),
    ('true_episode_success', 'TS', 'float'),
    ('episode_reward_attached', 'RA', 'float'),
    ('true_episode_reward_attached', 'TRA', 'float'),
    ('true_episode_success_attached', 'TSA', 'float'),
    ('success_rate_attached','SRA','float'),
    ('success_rate','SR','float'),
    ('div', 'DIV', 'float')
]

# 'episode_reward_attached', 'success_rate_attached', 'true_episode_reward_attached', 'true_episode_success_attached'
# true_episode_success_attached

AGENT_TRAIN_FORMAT = {
    'sac': [
        ('batch_reward', 'BR', 'float'),
        ('actor_loss', 'ALOSS', 'float'),
        ('critic_loss', 'CLOSS', 'float'),
        ('alpha_loss', 'TLOSS', 'float'),
        ('alpha_value', 'TVAL', 'float'),
        ('actor_entropy', 'AENT', 'float'),
        
        ('total_loss', 'TOTALLOSS', 'float'),
        ('cpl_loss', 'CPLLOSS', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        ('accuracy','AV','float'),
    ],
    'sac_qpa_diruncertain':[
        ('batch_reward', 'BR', 'float'),
        ('actor_loss', 'ALOSS', 'float'),
        ('critic_loss', 'CLOSS', 'float'),
        ('alpha_loss', 'TLOSS', 'float'),
        ('alpha_value', 'TVAL', 'float'),
        ('actor_entropy', 'AENT', 'float'),
        
        ('total_loss', 'TOTALLOSS', 'float'),
        ('cpl_loss', 'CPLLOSS', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        ('accuracy','AV','float'),
        ('attachcritic_loss','ACLOSS','float'),
        ('sum_diff_g_dir_rate','GCONFLICTRATE','float')
    ],
    'sac_qpa': [
        ('batch_reward', 'BR', 'float'),
        ('actor_loss', 'ALOSS', 'float'),
        ('critic_loss', 'CLOSS', 'float'),
        ('alpha_loss', 'TLOSS', 'float'),
        ('alpha_value', 'TVAL', 'float'),
        ('actor_entropy', 'AENT', 'float'),
        
        ('total_loss', 'TOTALLOSS', 'float'),
        ('cpl_loss', 'CPLLOSS', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        ('accuracy','AV','float'),
    ],
    'sac_rm': [
        ('batch_reward', 'BR', 'float'),
        ('actor_loss', 'ALOSS', 'float'),
        ('critic_loss', 'CLOSS', 'float'),
        # criticbaseloss
        ('criticbaseloss', 'CBLOSS', 'float'),
        ('alpha_loss', 'TLOSS', 'float'),
        ('alpha_value', 'TVAL', 'float'),
        ('actor_entropy', 'AENT', 'float'),
        
        
        ('total_loss', 'TOTALLOSS', 'float'),
        ('cpl_loss', 'CPLLOSS', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        ('accuracy','AV','float'),
    ],
    'sac_ra': [
        ('batch_reward', 'BR', 'float'),
        ('actor_loss', 'ALOSS', 'float'),
        ('critic_loss', 'CLOSS', 'float'),
        ('alpha_loss', 'TLOSS', 'float'),
        ('alpha_value', 'TVAL', 'float'),
        ('actor_entropy', 'AENT', 'float'),
        
        ('total_loss', 'TOTALLOSS', 'float'),
        ('cpl_loss', 'CPLLOSS', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        ('accuracy','AV','float'),
    ],
    'sac_simple': [
        ('batch_reward', 'BR', 'float'),
        ('actor_loss', 'ALOSS', 'float'),
        ('critic_loss', 'CLOSS', 'float'),
        ('alpha_loss', 'TLOSS', 'float'),
        ('alpha_value', 'TVAL', 'float'),
        ('actor_entropy', 'AENT', 'float'),
        ('kl_loss', 'KLLOSS', 'float'),
        
        ('total_loss', 'TOTALLOSS', 'float'),
        ('cpl_loss', 'CPLLOSS', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        ('accuracy','AV','float'),
    ],
    'sac_wm': [
        ('batch_reward', 'BR', 'float'),
        ('actor_loss', 'ALOSS', 'float'),
        ('critic_loss', 'CLOSS', 'float'),
        ('alpha_loss', 'TLOSS', 'float'),
        ('alpha_value', 'TVAL', 'float'),
        ('actor_entropy', 'AENT', 'float'),
        ('kl_loss', 'KLLOSS', 'float'),
        
        ('wmloss', 'WMLOSS', 'float'),
        ('total_loss', 'TOTALLOSS', 'float'),
        ('cpl_loss', 'CPLLOSS', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        ('accuracy','AV','float'),
    ],
    'cpl':[
        # ('batch_reward', 'BR', 'float'),
        ('batch_reward', 'BR', 'float'),
        ('actor_loss', 'ALOSS', 'float'),
        ('critic_loss', 'CLOSS', 'float'),
        ('alpha_loss', 'TLOSS', 'float'),
        ('alpha_value', 'TVAL', 'float'),
        ('actor_entropy', 'AENT', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        
        ('total_loss', 'TOTALLOSS', 'float'),
        ('cpl_loss', 'CPLLOSS', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        ('accuracy','AV','float'),
    ],
    'noisecpl':[
        # ('batch_reward', 'BR', 'float'),
        ('batch_reward', 'BR', 'float'),
        ('actor_loss', 'ALOSS', 'float'),
        ('critic_loss', 'CLOSS', 'float'),
        ('alpha_loss', 'TLOSS', 'float'),
        ('alpha_value', 'TVAL', 'float'),
        ('actor_entropy', 'AENT', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        ('kl_loss', 'KLLOSS', 'float'),
        ('kbest_max','KB_MAX','float'),
        ('kbest_min','KB_MIN','float'),
        
        ('total_loss', 'TOTALLOSS', 'float'),
        ('cpl_loss', 'CPLLOSS', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        ('accuracy','AV','float'),
    ],
    'cal':[
        # ('batch_reward', 'BR', 'float'),
        ('batch_reward', 'BR', 'float'),
        ('actor_loss', 'ALOSS', 'float'),
        ('critic_loss', 'CLOSS', 'float'),
        ('alpha_loss', 'TLOSS', 'float'),
        ('total_actor_loss', 'TALOSS', 'float'),
        ('alpha_value', 'TVAL', 'float'),
        ('actor_entropy', 'AENT', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        ('kl_loss', 'KLLOSS', 'float'),
        ('kbest_max','KB_MAX','float'),
        ('kbest_min','KB_MIN','float'),
        
        ('total_loss', 'TOTALLOSS', 'float'),
        ('cal_loss', 'CALLOSS', 'float'),
        ('reg_loss', 'REGLOSS', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        
        ('kl_loss', 'KLLOSS', 'float'),
        ('total_actor_loss', 'TACTORLOSS', 'float'),
        ('actor_loss', 'ACTORLOSS', 'float'),
        
        ('accuracy','AV','float'),
        
        # total_actor_loss
    ],
    'softcal':[
        # ('batch_reward', 'BR', 'float'),
        ('batch_reward', 'BR', 'float'),
        ('critic_loss', 'CLOSS', 'float'),
        ('alpha_loss', 'ALPHALOSS', 'float'),
        ('total_actor_loss', 'TALOSS', 'float'),
        ('alpha_value', 'AlphaVAL', 'float'),
        ('actor_entropy', 'AENT', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        ('kl_loss', 'KLLOSS', 'float'),
        ('kbest_max','KB_MAX','float'),
        ('kbest_min','KB_MIN','float'),
        
        ('total_loss', 'TOTALLOSS', 'float'),
        ('cal_loss', 'CALLOSS', 'float'),
        ('reg_loss', 'REGLOSS', 'float'),
        ('v_loss', 'VLOSS', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        
        
        ('kl_loss', 'KLLOSS', 'float'),
        ('total_actor_loss', 'TACTORLOSS', 'float'),
        ('actor_loss', 'ACTORLOSS', 'float'),
        
        ('accuracy','AV','float'),
        
        # total_actor_loss
    ],
    'sac_attached':[
        ('batch_reward', 'BR', 'float'),
        ('actor_loss', 'ALOSS', 'float'),
        ('critic_loss', 'CLOSS', 'float'),
        ('alpha_loss', 'TLOSS', 'float'),
        ('alpha_value', 'TVAL', 'float'),
        ('actor_entropy', 'AENT', 'float'),

        ('total_loss', 'TOTALLOSS', 'float'),
        ('cpl_loss', 'CPLLOSS', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        ('accuracy','AV','float'),
    ],
    'criticcpl':[
        ('batch_reward', 'BR', 'float'),
        ('actor_loss', 'ALOSS', 'float'),
        ('critic_loss', 'CLOSS', 'float'),
        ('alpha_loss', 'TLOSS', 'float'),
        ('alpha_value', 'TVAL', 'float'),
        ('actor_entropy', 'AENT', 'float'),

        ('total_loss', 'TOTALLOSS', 'float'),
        ('cpl_loss', 'CPLLOSS', 'float'),
        ('bc_loss', 'BCLOSS', 'float'),
        ('accuracy','AV','float'),
    ],
    'ppo': [
        ('batch_reward', 'BR', 'float'),
    ],
}


class AverageMeter(object):
    def __init__(self):
        self._sum = 0
        self._count = 0

    def update(self, value, n=1):
        self._sum += value
        self._count += n

    def value(self):
        return self._sum / max(1, self._count)


class MetersGroup(object):
    def __init__(self, file_name, formating):
        self._csv_file_name = self._prepare_file(file_name, 'csv')
        self._formating = formating
        self._meters = defaultdict(AverageMeter)
        self._csv_file = open(self._csv_file_name, 'w')
        self._csv_writer = None

    def _prepare_file(self, prefix, suffix):
        file_name = f'{prefix}.{suffix}'
        if os.path.exists(file_name):
            os.remove(file_name)
        return file_name

    def log(self, key, value, n=1):
        self._meters[key].update(value, n)

    def _prime_meters(self):
        data = dict()
        for key, meter in self._meters.items():
            if key.startswith('train'):
                key = key[len('train') + 1:]
            else:
                key = key[len('eval') + 1:]
            key = key.replace('/', '_')
            data[key] = meter.value()
        return data

    def _dump_to_csv(self, data):
        if self._csv_writer is None:
            self._csv_writer = csv.DictWriter(self._csv_file,
                                              fieldnames=sorted(data.keys()),
                                              restval=0.0)
            self._csv_writer.writeheader()
        self._csv_writer.writerow(data)
        self._csv_file.flush()

    def _format(self, key, value, ty):
        if ty == 'int':
            value = int(value)
            return f'{key}: {value}'
        elif ty == 'float':
            return f'{key}: {value:.04f}'
        elif ty == 'time':
            return f'{key}: {value:04.1f} s'
        else:
            raise f'invalid format type: {ty}'

    def _dump_to_console(self, data, prefix):
        prefix = colored(prefix, 'yellow' if prefix == 'train' else 'green')
        pieces = [f'| {prefix: <14}']
        for key, disp_key, ty in self._formating:
            value = data.get(key, 0)
            pieces.append(self._format(disp_key, value, ty))
        print(' | '.join(pieces))

    def dump(self, step, prefix, save=True):
        if len(self._meters) == 0:
            return
        if save:
            data = self._prime_meters()
            data['step'] = step
            self._dump_to_csv(data)
            self._dump_to_console(data, prefix)
        self._meters.clear()


class Logger(object):
    def __init__(self,
                 log_dir,
                 save_tb=False,
                 log_frequency=10000,
                 agent='sac'):
        self._log_dir = log_dir
        self._log_frequency = log_frequency
        if save_tb:
            tb_dir = os.path.join(log_dir, 'tb')
            if os.path.exists(tb_dir):
                try:
                    shutil.rmtree(tb_dir)
                except:
                    print("logger.py warning: Unable to remove tb directory")
                    pass
            self._sw = SummaryWriter(tb_dir)
        else:
            self._sw = None
        # each agent has specific output format for training
        assert agent in AGENT_TRAIN_FORMAT
        train_format = COMMON_TRAIN_FORMAT + AGENT_TRAIN_FORMAT[agent]
        self._train_mg = MetersGroup(os.path.join(log_dir, 'train'),
                                     formating=train_format)
        self._eval_mg = MetersGroup(os.path.join(log_dir, 'eval'),
                                    formating=COMMON_EVAL_FORMAT)

    def _should_log(self, step, log_frequency):
        log_frequency = log_frequency or self._log_frequency
        return step % log_frequency == 0

    def _try_sw_log(self, key, value, step):
        if self._sw is not None:
            self._sw.add_scalar(key, value, step)

    def _try_sw_log_video(self, key, frames, step):
        if self._sw is not None:
            frames = torch.from_numpy(np.array(frames))
            frames = frames.unsqueeze(0)
            self._sw.add_video(key, frames, step, fps=30)

    def _try_sw_log_histogram(self, key, histogram, step):
        if self._sw is not None:
            self._sw.add_histogram(key, histogram, step)

    def log(self, key, value, step, n=1, log_frequency=1):
        if not self._should_log(step, log_frequency):
            return
        assert key.startswith('train') or key.startswith('eval')
        if type(value) == torch.Tensor:
            value = value.item()
        self._try_sw_log(key, value / n, step)
        mg = self._train_mg if key.startswith('train') else self._eval_mg
        mg.log(key, value, n)

    def log_param(self, key, param, step, log_frequency=None):
        if not self._should_log(step, log_frequency):
            return
        self.log_histogram(key + '_w', param.weight.data, step)
        if hasattr(param.weight, 'grad') and param.weight.grad is not None:
            self.log_histogram(key + '_w_g', param.weight.grad.data, step)
        if hasattr(param, 'bias') and hasattr(param.bias, 'data'):
            self.log_histogram(key + '_b', param.bias.data, step)
            if hasattr(param.bias, 'grad') and param.bias.grad is not None:
                self.log_histogram(key + '_b_g', param.bias.grad.data, step)

    def log_video(self, key, frames, step, log_frequency=None):
        if not self._should_log(step, log_frequency):
            return
        assert key.startswith('train') or key.startswith('eval')
        self._try_sw_log_video(key, frames, step)

    def log_histogram(self, key, histogram, step, log_frequency=None):
        if not self._should_log(step, log_frequency):
            return
        assert key.startswith('train') or key.startswith('eval')
        self._try_sw_log_histogram(key, histogram, step)

    def dump(self, step, save=True, ty=None):
        if ty is None:
            self._train_mg.dump(step, 'train', save)
            self._eval_mg.dump(step, 'eval', save)
        elif ty == 'eval':
            self._eval_mg.dump(step, 'eval', save)
        elif ty == 'train':
            self._train_mg.dump(step, 'train', save)
        else:
            raise f'invalid log type: {ty}'
