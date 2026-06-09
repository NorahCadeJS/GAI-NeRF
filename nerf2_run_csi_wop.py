# -*- coding: utf-8 -*-
"""GAI-NeRF MIMO (CSI) runner.

Shares the exact training scaffold of the RFID runner (DDP-compatible
constructor, checkpoint I/O, finite-gradient gate) and only swaps the
dataset-specific rendering / loss / evaluation:

  - input layout per sample: [uplink(52), rays_o(3), rays_d(9*36*3)]
  - target: downlink CSI (26 real + 26 imag = 52)
  - renderer: Renderer_CSI.render_csi(uplink, rays_o, rays_d) -> (csi, loss_dict)
"""

import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import argparse
from shutil import copyfile

import numpy as np
import torch
import torch.optim as optim
import yaml
import scipy.io as scio
from einops import rearrange
from torch.utils.data import DataLoader
from tqdm import tqdm

# Tensorboard is optional: prefer tensorboardX, fall back to torch's, then None.
try:
    from tensorboardX import SummaryWriter  # type: ignore
except ImportError:
    try:
        from torch.utils.tensorboard import SummaryWriter  # type: ignore
    except Exception:
        SummaryWriter = None  # type: ignore

from dataloader import dataset_dict, split_dataset
from model_new import NeRF2, sig2mse, csi2snr
from renderer import renderer_dict
from utils_file.logger import logger_config


class NeRF2_Runner():
    """MIMO CSI training / evaluation runner.

    Interface contract (consumed by `nerf2_run_ddp.main_worker`):
        constructor: NeRF2_Runner(mode, dataset_type, params, m, n, id, **yaml)
        attributes:  nerf2_network, batch_size, train_set, test_set, devices
        method:      train()
    """

    def __init__(self, mode, dataset_type, params=None, m='pga', n=None,
                 id=None, **kwargs):

        kwargs_path = kwargs['path']
        kwargs_render = dict(kwargs['render'])
        kwargs_network = dict(kwargs['networks'])
        kwargs_train = dict(kwargs['train'])

        self.mode = mode
        self.dataset_type = dataset_type
        self.m = m
        self.n = n
        self.id = id

        # Optional override of training hyperparameters via `params` dict.
        if params:
            if 'lr' in params:   kwargs_train['lr']            = params['lr']
            if 'wd' in params:   kwargs_train['weight_decay']  = params['wd']
            if 'em' in params:   kwargs_train['eta_min']       = params['em']
            if 'T_0' in params:  kwargs_train['T_max']         = params['T_0']

        # Path settings
        self.expname = kwargs_path['expname']
        self.datadir = kwargs_path['datadir']
        self.logdir  = kwargs_path['logdir']
        self.devices = torch.device('cuda')

        # Logger / tensorboard (rank 0 only in DDP runs)
        self.rank = int(os.environ.get('RANK', 0))
        os.makedirs(os.path.join(self.logdir, self.expname), exist_ok=True)
        log_savepath = os.path.join(self.logdir, self.expname, 'logger.log')
        self.logger = logger_config(log_savepath=log_savepath, logging_name='nerf2')
        if self.rank == 0:
            self.logger.info("expname:%s, datadir:%s, logdir:%s",
                             self.expname, self.datadir, self.logdir)
            if SummaryWriter is not None:
                self.writer = SummaryWriter(
                    os.path.join(self.logdir, self.expname, 'tensorboard'))
            else:
                self.logger.warning("tensorboard backend unavailable; "
                                    "training metrics will not be logged.")
                self.writer = None
        else:
            self.writer = None

        # Network
        kwargs_network = dict(kwargs_network)
        kwargs_network['m'] = m
        # Keep the model's sample count in sync with the renderer's: the
        # ray-tracing head reshapes by n_samples, so a render/model mismatch
        # corrupts that reshape (einsum shape error).
        kwargs_network['n_samples'] = kwargs_render['n_samples']
        self.nerf2_network = NeRF2(**kwargs_network).to(self.devices)

        params_list = list(self.nerf2_network.parameters())
        self.optimizer = torch.optim.Adam(
            params_list,
            lr=float(kwargs_train['lr']),
            weight_decay=float(kwargs_train['weight_decay']),
            betas=(0.9, 0.999),
        )
        self.cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer=self.optimizer,
            T_max=float(kwargs_train['T_max']),
            eta_min=float(kwargs_train['eta_min']),
            last_epoch=-1,
        )

        # Renderer
        renderer_cls = renderer_dict[kwargs_render['mode']]
        renderer_kwargs = dict(kwargs_render)
        renderer_kwargs['m'] = m
        self.renderer = renderer_cls(networks_fn=self.nerf2_network,
                                     **renderer_kwargs)
        self.scale_worldsize = kwargs_render['scale_worldsize']

        if self.rank == 0:
            total_params = sum(p.numel() for p in params_list if p.requires_grad)
            self.logger.info("Total number of parameters: %s", total_params)

        # Train settings
        self.current_iteration = 1
        if kwargs_train.get('load_ckpt') or mode == 'test':
            self.load_checkpoints()
        self.batch_size = kwargs_train['batch_size']
        self.total_iterations = kwargs_train['total_iterations']
        self.save_freq = kwargs_train['save_freq']

        # Dataset
        dataset_cls = dataset_dict[dataset_type]
        train_index = os.path.join(self.datadir, "train_index.txt")
        test_index  = os.path.join(self.datadir, "test_index.txt")
        if not os.path.exists(train_index) or not os.path.exists(test_index):
            split_dataset(self.datadir, ratio=0.8, dataset_type=dataset_type)
        if self.rank == 0:
            self.logger.info("Loading training set...")
        self.train_set = dataset_cls(self.datadir, train_index, self.scale_worldsize)
        if self.rank == 0:
            self.logger.info("Loading test set...")
        self.test_set  = dataset_cls(self.datadir, test_index,  self.scale_worldsize)

        # Non-DDP fallback loaders (main_worker overrides these for DDP).
        self.train_iter = DataLoader(self.train_set, batch_size=self.batch_size,
                                     shuffle=True, num_workers=0)
        self.test_iter  = DataLoader(self.test_set,  batch_size=self.batch_size,
                                     shuffle=False, num_workers=0)
        if self.rank == 0:
            self.logger.info("Train set size:%d, Test set size:%d",
                             len(self.train_set), len(self.test_set))

        self.is_distributed = False
        self.world_size = 1

    # ------------------------------------------------------------------ #
    # Checkpoint I/O                                                      #
    # ------------------------------------------------------------------ #
    def _bare_network(self):
        """Return the underlying NeRF2 module (unwrap DDP if needed)."""
        net = self.nerf2_network
        return net.module if hasattr(net, 'module') else net

    def load_checkpoints(self):
        ckptsdir = os.path.join(self.logdir, self.expname, 'ckpts')
        os.makedirs(ckptsdir, exist_ok=True)
        ckpts = [os.path.join(ckptsdir, f)
                 for f in sorted(os.listdir(ckptsdir)) if 'tar' in f]
        if self.rank == 0:
            self.logger.info('Found ckpts %s', ckpts)
        if len(ckpts) == 0:
            return
        ckpt_path = ckpts[-1]
        if self.rank == 0:
            self.logger.info('Loading ckpt %s', ckpt_path)
        ckpt = torch.load(ckpt_path, map_location=self.devices)
        self._bare_network().load_state_dict(ckpt['nerf2_network_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        self.cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer=self.optimizer, T_max=20, eta_min=1e-5)
        self.cosine_scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        self.current_iteration = ckpt['current_iteration']

    def save_checkpoint(self):
        ckptsdir = os.path.join(self.logdir, self.expname, 'ckpts')
        os.makedirs(ckptsdir, exist_ok=True)
        model_lst = [x for x in sorted(os.listdir(ckptsdir)) if x.endswith('.tar')]
        if len(model_lst) > 2:
            os.remove(os.path.join(ckptsdir, model_lst[0]))
        ckptname = os.path.join(ckptsdir,
                                '{:06d}.tar'.format(self.current_iteration))
        torch.save({
            'current_iteration': self.current_iteration,
            'nerf2_network_state_dict': self._bare_network().state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.cosine_scheduler.state_dict(),
        }, ckptname)
        return ckptname

    # ------------------------------------------------------------------ #
    # Training                                                            #
    # ------------------------------------------------------------------ #
    def train(self):
        if self.rank == 0:
            self.logger.info("Start training. Current Iteration:%d",
                             self.current_iteration)
        self.renderer.network_fn = self.nerf2_network

        while self.current_iteration <= self.total_iterations:
            pbar_disable = (self.rank != 0)
            with tqdm(total=len(self.train_iter),
                      desc=f"Iter {self.current_iteration}/{self.total_iterations}",
                      disable=pbar_disable) as pbar:
                for train_input, train_label in self.train_iter:
                    if self.current_iteration > self.total_iterations:
                        break

                    train_input = train_input.to(self.devices)
                    train_label = train_label.to(self.devices)

                    # CSI input layout: [uplink(52), rays_o(3), rays_d(9*36*3)]
                    uplink = train_input[:, :52]
                    rays_o = train_input[:, 52:55]
                    rays_d = train_input[:, 55:]

                    # pga render_csi returns the network output directly:
                    # [B, 52] real = 26 real + 26 imag, matching the [B, 52] target.
                    predict_downlink, _ = self.renderer.render_csi(uplink, rays_o, rays_d)
                    loss = sig2mse(predict_downlink, train_label)

                    self.optimizer.zero_grad()
                    loss.backward()

                    # Finite-gradient gate (see RFID/BLE runner for rationale).
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.nerf2_network.parameters(), max_norm=1.0)
                    if not torch.isfinite(grad_norm):
                        self._nan_skips = getattr(self, '_nan_skips', 0) + 1
                        if self.rank == 0:
                            self.logger.warning(
                                "Non-finite grad at iter %d (norm=%s, loss=%.6f); "
                                "skipping step (total skips=%d)",
                                self.current_iteration, grad_norm.item(),
                                loss.item(), self._nan_skips)
                        self.optimizer.zero_grad(set_to_none=True)
                        self.cosine_scheduler.step()
                        self.current_iteration += 1
                        pbar.update(1)
                        continue

                    self.optimizer.step()
                    self.cosine_scheduler.step()
                    self.current_iteration += 1

                    if self.rank == 0 and self.writer is not None:
                        self.writer.add_scalar('Loss/loss', loss.item(),
                                               self.current_iteration)
                    pbar.update(1)
                    pbar.set_description(
                        f"Iter {self.current_iteration}/{self.total_iterations}")
                    pbar.set_postfix_str(
                        'loss = {:.6f}, lr = {:.6f}'.format(
                            loss.item(),
                            self.optimizer.param_groups[0]['lr']))

                    if (self.current_iteration % self.save_freq == 0
                            and self.rank == 0):
                        ckptname = self.save_checkpoint()
                        pbar.write('Saved checkpoints at {}'.format(ckptname))

    # ------------------------------------------------------------------ #
    # Evaluation                                                          #
    # ------------------------------------------------------------------ #
    def eval_network_csi(self):
        if self.rank == 0:
            self.logger.info("Start evaluation")
        self.renderer.network_fn = self.nerf2_network
        self.nerf2_network.eval()

        n_bs = self.test_set.n_bs       # number of base-station antennas
        n_data = len(self.test_set)     # number of test samples

        all_pred_csi = torch.zeros((n_data, 26), dtype=torch.complex64)
        all_gt_csi = torch.zeros((n_data, 26), dtype=torch.complex64)
        with torch.no_grad():
            for idx, (test_input, test_label) in enumerate(self.test_iter):
                test_input = test_input.to(self.devices)
                test_label = test_label.to(self.devices)
                uplink = test_input[:, :52]
                rays_o = test_input[:, 52:55]
                rays_d = test_input[:, 55:]
                predict_downlink, _ = self.renderer.render_csi(uplink, rays_o, rays_d)
                # [B, 52] real -> complex [B, 26] (first 26 real, last 26 imag).
                predict_downlink = predict_downlink[:, :26] + 1j * predict_downlink[:, 26:]
                gt_downlink = test_label[:, :26] + 1j * test_label[:, 26:]
                predict_downlink = self.test_set.denormalize_csi(predict_downlink)
                gt_downlink = self.test_set.denormalize_csi(gt_downlink)
                bs = predict_downlink.shape[0]
                all_pred_csi[idx*self.batch_size: idx*self.batch_size+bs] = predict_downlink.cpu()
                all_gt_csi[idx*self.batch_size: idx*self.batch_size+bs] = gt_downlink.cpu()

        all_pred_csi = rearrange(all_pred_csi, '(n n_bs) c -> n n_bs c', n_bs=n_bs)
        all_gt_csi = rearrange(all_gt_csi, '(n n_bs) c -> n n_bs c', n_bs=n_bs)
        snr = csi2snr(all_pred_csi, all_gt_csi)
        med_snr = float(torch.median(snr))
        if self.rank == 0:
            self.logger.info("Median SNR: %.2f", med_snr)
            scio.savemat(os.path.join(self.logdir, self.expname, "result.mat"),
                         {'pred_csi': all_pred_csi.cpu().numpy(),
                          'gt_csi': all_gt_csi.cpu().numpy(),
                          'snr': snr.cpu().numpy()})
        return med_snr


# ---------------------------------------------------------------------- #
# Standalone CLI (non-DDP)                                               #
# ---------------------------------------------------------------------- #
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/mimo-csi2.yml')
    parser.add_argument('--gpu',    type=int, default=0)
    parser.add_argument('--mode',   type=str, default='train')
    parser.add_argument('--dataset_type', type=str, default='mimo')
    parser.add_argument('--m',  type=str, default='pga')
    parser.add_argument('--n',  type=str, default='optuna')
    parser.add_argument('--id', type=int, default=1)
    args = parser.parse_args()
    torch.cuda.set_device(args.gpu)

    with open(args.config) as f:
        kwargs = yaml.safe_load(f)

    if args.mode == 'train':
        logdir = os.path.join(kwargs['path']['logdir'], kwargs['path']['expname'])
        os.makedirs(logdir, exist_ok=True)
        copyfile(args.config, os.path.join(logdir, 'config.yml'))

    worker = NeRF2_Runner(mode=args.mode, dataset_type=args.dataset_type,
                          params=None, m=args.m, n=args.n, id=args.id,
                          **kwargs)
    if args.mode == 'train':
        worker.train()
    else:
        worker.eval_network_csi()
