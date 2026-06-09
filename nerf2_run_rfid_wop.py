# -*- coding: utf-8 -*-
"""NeRF2 RFID (spectrum) runner.

Restored from the historical `nerf2_runner.py` (commit f95d7d0) and adapted to
the current interfaces:
  - model lives in `model_new.py` (NeRF2 now needs the `m` switch)
  - `Renderer_spectrum.render_ss(...)` now takes `j, logdir, expname` and
    returns `(receive_ss, extras)`
  - utility modules live under `utils_file/`
  - `nerf2_run_ddp.py` wraps `worker.nerf2_network` in DistributedDataParallel
    after __init__; we re-point `self.renderer.network_fn` at the start of
    `train()` / `eval_network_spectrum()`.
"""

import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import argparse
from shutil import copyfile

import numpy as np
import torch
import torch.distributed as dist
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

# skimage is only used during eval; defer to avoid env-import failures at module load.
def _ssim(*args, **kwargs):
    from skimage.metrics import structural_similarity
    return structural_similarity(*args, **kwargs)
ssim = _ssim

# Tensorboard is optional: prefer tensorboardX, fall back to torch's, then None.
try:
    from tensorboardX import SummaryWriter  # type: ignore
except ImportError:
    try:
        from torch.utils.tensorboard import SummaryWriter  # type: ignore
    except Exception:
        SummaryWriter = None  # type: ignore

from dataloader import dataset_dict, split_dataset
from model_new import NeRF2, sig2mse
from renderer import renderer_dict
from utils_file.data_painter import paint_spectrum_compare
from utils_file.logger import logger_config


class NeRF2_Runner():
    """RFID training / evaluation runner.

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

        # Optional override of training hyperparameters via `params` dict
        # produced by `nerf2_run_ddp.get_default_params`.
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

        # Logger / tensorboard — only on rank 0 in DDP runs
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

        # Non-DDP fallback loaders. `nerf2_run_ddp.main_worker` overrides
        # train_iter / test_iter with distributed-sampler versions before
        # calling .train(), but standalone invocations need these here.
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
    # Checkpoint I/O                                                     #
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
        # Re-point renderer at the (possibly DDP-wrapped) network.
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

                    rays_o = train_input[:, :3]
                    rays_d = train_input[:, 3:6]
                    tx_o   = train_input[:, 6:9]

                    predict_spectrum, _ = self.renderer.render_ss(
                        tx_o, rays_o, rays_d,
                        self.current_iteration, self.logdir, self.expname)
                    loss = sig2mse(predict_spectrum, train_label.view(-1))

                    self.optimizer.zero_grad()
                    loss.backward()

                    # --- Finite-gradient gate (the real NaN defense) ---------
                    # The crash is NOT a NaN loss — it's a NaN *gradient* from the
                    # GATr/pga path. clip_grad_norm_ can't help: a NaN grad makes
                    # the total norm NaN, scaling every grad to NaN, which
                    # optimizer.step() then writes into the weights → next
                    # forward sees NaN inputs. So we must gate the STEP on grad
                    # finiteness, not loss. clip_grad_norm_ conveniently returns
                    # the total norm, which is NaN/Inf iff some grad is.
                    # DDP all-reduces grads during backward, so this norm is
                    # identical on every rank → all ranks skip together (no
                    # desync).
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
    def eval_network_spectrum(self):
        if self.rank == 0:
            self.logger.info("Start evaluation")
        self.renderer.network_fn = self.nerf2_network
        self.nerf2_network.eval()

        os.makedirs(os.path.join(self.logdir, self.expname, 'pred_spectrum'),
                    exist_ok=True)
        pred2next = torch.zeros((0))
        gt2next   = torch.zeros((0))
        save_img_idx = 0
        all_ssim = []

        with torch.no_grad():
            for test_input, test_label in self.test_iter:
                test_input = test_input.to(self.devices)
                test_label = test_label.to(self.devices)
                rays_o = test_input[:, :3]
                rays_d = test_input[:, 3:6]
                tx_o   = test_input[:, 6:9]

                pred_spectrum, _ = self.renderer.render_ss(
                    tx_o, rays_o, rays_d,
                    save_img_idx, self.logdir, self.expname)

                pred_spectrum = pred_spectrum.detach().cpu()
                gt_spectrum   = test_label.detach().cpu()
                pred_spectrum = torch.cat((pred2next, pred_spectrum), dim=0)
                gt_spectrum   = torch.cat((gt2next,   gt_spectrum),   dim=0)
                num_spectrum  = len(pred_spectrum) // (360 * 90)
                pred2next = pred_spectrum[num_spectrum * 360 * 90:]
                gt2next   = gt_spectrum  [num_spectrum * 360 * 90:]

                for i in range(num_spectrum):
                    pred_i = pred_spectrum[i*360*90:(i+1)*360*90].numpy().reshape(90, 360)
                    gt_i   = gt_spectrum  [i*360*90:(i+1)*360*90].numpy().reshape(90, 360)
                    pixel_error = np.mean(abs(pred_i - gt_i))
                    ssim_i = ssim(pred_i, gt_i, data_range=1, multichannel=False)
                    if self.rank == 0:
                        self.logger.info(
                            "Spectrum %d, Mean pixel error = %.6f; SSIM = %.6f",
                            save_img_idx, pixel_error, ssim_i)
                        paint_spectrum_compare(
                            pred_i, gt_i,
                            save_path=os.path.join(
                                self.logdir, self.expname,
                                'pred_spectrum', f'{save_img_idx}.png'))
                    all_ssim.append(ssim_i)
                    if self.rank == 0:
                        self.logger.info("Median SSIM is %.6f",
                                         float(np.median(all_ssim)))
                    save_img_idx += 1

        if self.rank == 0:
            np.savetxt(os.path.join(self.logdir, self.expname, 'all_ssim.txt'),
                       all_ssim, fmt='%.4f')
        return float(np.median(all_ssim)) if all_ssim else 0.0


# ---------------------------------------------------------------------- #
# Standalone CLI (non-DDP) — handy for single-GPU smoke tests.            #
# ---------------------------------------------------------------------- #
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/rfid-spectrum.yml')
    parser.add_argument('--gpu',    type=int, default=0)
    parser.add_argument('--mode',   type=str, default='train')
    parser.add_argument('--dataset_type', type=str, default='rfid')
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
        worker.eval_network_spectrum()
