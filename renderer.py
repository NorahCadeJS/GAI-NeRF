# -*- coding: utf-8 -*-
"""code for ray marching and signal rendering
"""
from math import inf, nan
from re import T
from sqlite3 import Time
import matplotlib.pyplot as plt
from tracemalloc import get_object_traceback
import torch
import numpy as np
import torch.nn.functional as F
import scipy.constants as sc
from einops import rearrange, repeat
import torch.nn as nn
from einops import rearrange
from functorch import jacrev, vmap
import os
import torch.nn.utils.prune as prune
import captum
from captum.attr import Occlusion
from utils import *

def helmholtz_residual_loss(model, x, k, clamp_grad_norm=True):
    x = x.clone().detach().requires_grad_(True)
    u = model(x)
    u = torch.tanh(u)  # clamp to [-1, 1]

    # Trace of Hessian = Laplacian approximation
    grad_u = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    lap = 0.0
    for i in range(x.shape[1]):
        grad_u_i = grad_u[:, i:i+1]
        grad2 = torch.autograd.grad(grad_u_i, x, grad_outputs=torch.ones_like(grad_u_i),
                                    create_graph=True, retain_graph=True)[0][:, i:i+1]
        lap += grad2

    residual = lap + (k ** 2) * u
    residual = torch.nan_to_num(residual, nan=0.0, posinf=1e3, neginf=-1e3)  # improve numerical stability
    return torch.mean(residual ** 2)




def implicit_diffraction_loss(field, tx_pos, sampled_pts):
    if torch.is_complex(field):
        field = torch.abs(field)
    field = field.view(-1)

    dist = torch.cdist(sampled_pts, sampled_pts)  # [B, B]
    k = min(3, sampled_pts.shape[0] - 1)
    _, idx = torch.topk(dist, k + 1, largest=False, dim=1)
    idx = idx[:, 1:]  # remove self

    # vectorized
    field_i = field.unsqueeze(1).expand(-1, k)
    field_neighbors = field[idx]
    spatial_dist = dist.gather(1, idx).clamp(min=1e-2)
    smooth_loss = torch.mean(torch.abs(field_i - field_neighbors) / spatial_dist)

    dist2tx = torch.norm(sampled_pts - tx_pos, dim=1)
    sort_idx = torch.argsort(dist2tx)
    field_sorted = field[sort_idx]
    mono_loss = F.relu(field_sorted[1:] - field_sorted[:-1]).mean()

    loss = 0.5 * smooth_loss + 0.5 * mono_loss
    if torch.isnan(loss) or torch.isinf(loss):
        raise ValueError("Diffraction loss contains NaN or Inf")
    return loss




def diffraction_loss(field, rx_pos):
    if rx_pos.shape[0] < 2:
        return torch.tensor(0.0, device=field.device)

    if torch.is_complex(field):
        field = torch.abs(field)
    field = field.view(-1)

    dist = torch.cdist(rx_pos, rx_pos)  # [B, B]
    k = min(3, rx_pos.shape[0] - 1)
    _, idx = torch.topk(dist, k + 1, largest=False, dim=1)
    idx = idx[:, 1:]

    field_i = field.unsqueeze(1).expand(-1, k)
    field_neighbors = field[idx]
    spatial_dist = dist.gather(1, idx).clamp(min=1e-2)
    smooth_loss = torch.mean(torch.abs(field_i - field_neighbors) / spatial_dist)

    if torch.isnan(smooth_loss) or torch.isinf(smooth_loss):
        raise ValueError("Diffraction smooth loss contains NaN or Inf")
    return smooth_loss



def diffraction_loss_csi(field, rx_pos):
    """
    field: [B, 52] → predicted CSI, real+imag flattened
    rx_pos: [B, 3] → receiver position
    """

    # 1. recover complex CSI (26 complex subcarriers)
    field_complex = torch.complex(field[:, :26], field[:, 26:52])  # [B, 26]

    # 2. take the complex magnitude (can be changed to phase / log magnitude, etc.)
    field_mag = torch.log1p(torch.abs(field_complex))  # [B, 26]

    # 3. compute KNN spatial smoothness loss (vectorized)
    batch_size = rx_pos.shape[0]
    dist = torch.cdist(rx_pos, rx_pos)  # [B, B]
    k = min(3, batch_size - 1)
    _, idx = torch.topk(dist, k + 1, largest=False, dim=1)
    idx = idx[:, 1:]  # [B, k]

    # [B, k, 26] - obtain each point's neighbor CSI via batch gather
    field_neighbors = field_mag[idx]             # [B, k, 26]
    field_i = field_mag.unsqueeze(1).expand(-1, k, -1)  # [B, k, 26]
    diff = torch.norm(field_i - field_neighbors, dim=2)  # [B, k]

    spatial_dist = dist.gather(1, idx).clamp(min=1e-2)  # prevent division by an extremely small value

    smooth_loss = torch.mean(diff / spatial_dist)  # [B, k] → scalar
    return smooth_loss



class Renderer():

    def __init__(self, networks_fn, m, **kwargs) -> None:
        """
        Parameters
        -----------------
        near : float. The near bound of the rays
        far : float. The far bound of the rays
        n_samples: int. num of samples per ray
        """

        ## Rendering parameters
        self.network_fn = networks_fn
        self.n_samples = kwargs['n_samples']
        self.near = kwargs['near']
        self.far = kwargs['far']
        self.distance = self.far - self.near
        self.m = m
        # self.network_coarse = coarse_network
        # self.uniform_ratio = 0.01
        # self.warmup_step = 2000


    def sample_points(self, rays_o, rays_d, is_training):
        """sample points along rays

        Parameters
        ----------
        rays_o : tensor. [n_rays, 3]. The origin of rays
        rays_d : tensor. [n_rays, 3]. The direction of rays

        Returns
        -------
        pts : tensor. [n_rays, n_samples, 3]. The sampled points along rays
        t_vals : tensor. [n_rays, n_samples]. The distance from origin to each sampled point
        """
        shape = list(rays_o.shape)
        shape[-1] = 1
        t_vals = torch.linspace(0., 1., steps=self.n_samples, device=rays_o.device)  # scale t with near and far , evenly place each sample point from 0 to the max distance
        t_vals_fine = torch.linspace(0., 1., steps=self.n_samples * self.N_importance, device=rays_o.device)
        t_vals = self.near * (1.-t_vals) + self.far * (t_vals) 
        t_vals_fine = self.near * (1. - t_vals_fine) + self.far * t_vals_fine  
        t_vals = t_vals.expand(list(rays_o.shape[:-1]) + [self.n_samples])
        t_vals_fine = t_vals_fine.expand(list(rays_o.shape[:-1]) + [self.n_samples * self.N_importance])
        if is_training:
            delta_z_vals = torch.empty(36*9, 1, device=rays_o.device).uniform_(0.0, self.distance/self.n_samples)
            t_vals = t_vals + delta_z_vals
            t_vals_fine = t_vals_fine + delta_z_vals
        pts_course = rays_o[...,None,:] + rays_d[...,None,:] * t_vals[...,:,None] # p = o + td, [n_rays, n_samples, 3], ray origin position + direction * distance point along that direction
        pts_fine = rays_o[..., None, :] + rays_d[...,None,:] * t_vals_fine[...,:,None]
        return pts_course, pts_fine, t_vals, t_vals_fine
    
    def sample_points_original(self, rays_o, rays_d):
        """sample points along rays

        Parameters
        ----------
        rays_o : tensor. [n_rays, 3]. The origin of rays
        rays_d : tensor. [n_rays, 3]. The direction of rays

        Returns
        -------
        pts : tensor. [n_rays, n_samples, 3]. The sampled points along rays
        t_vals : tensor. [n_rays, n_samples]. The distance from origin to each sampled point
        """
        shape = list(rays_o.shape)
        shape[-1] = 1
        t_vals = torch.linspace(0., 1., steps=self.n_samples)  # scale t with near and far , evenly place each sample point from 0 to the max distance
        t_vals = t_vals.to(rays_o.device)
        t_vals = self.near * (1.-t_vals) + self.far * (t_vals)   
        t_vals[0] = 1e-10
        t_vals = t_vals.expand(list(rays_o.shape[:-1]) + [self.n_samples])
        pts = rays_o[...,None,:] + rays_d[...,None,:] * t_vals[...,:,None] # p = o + td, [n_rays, n_samples, 3], ray origin position + direction * distance point along that direction

        return pts, t_vals
    
    def sigma2weights(self, deltas, sigmas):
        # compute alpha by the formula (3)
        # if self.training:
        noise = torch.randn(sigmas.shape, device=sigmas.device)
        sigmas = sigmas + noise

        # alphas = 1-torch.exp(-deltas*torch.nn.ReLU()(sigmas)) # (N_rays, N_samples_)
        alphas = 1-torch.exp(-deltas*torch.nn.Softplus()(sigmas)) # (N_rays, N_samples_)
        alphas_shifted = torch.cat([torch.ones_like(alphas[..., :1]), 1-alphas+1e-10], -1) # [1, a1, a2, ...]
        weights = alphas * torch.cumprod(alphas_shifted, -1)[..., :-1] # (N_rays, N_samples_)
        return weights, alphas
    


class Renderer_spectrum(Renderer):
    """Renderer for spectrum (integral from single direction)
    """

    def __init__(self, networks_fn, **kwargs) -> None:
        """
        Parameters
        -----------------
        near : float. The near bound of the rays
        far : float. The far bound of the rays
        n_samples: int. num of samples per ray
        """
        super().__init__(networks_fn, **kwargs)
    
    



    def render_ss(self, tx, rays_o, rays_d, j, logdir, expname):
        """render the signal strength of each ray

        Parameters
        ----------
        tx: tensor. [batchsize, 3]. The position of the transmitter
        rays_o : tensor. [batchsize, 3]. The origin of rays
        rays_d : tensor. [batchsize, 3]. The direction of rays
        """

        # sample points along rays
        pts, t_vals = self.sample_points_original(rays_o, rays_d)

        # Expand views and tx to match the shape of pts
        view = rays_d[:, None].expand(pts.shape)
        tx = tx[:, None].expand(pts.shape)
        if self.m == 'mlpvae':
            raw, loss = self.network_fn(pts, view, tx)    # [batchsize, chunks, n_samples, 4]
            assert not torch.isnan(loss), f'Loss NaN'
            receive_ss = self.raw2outputs(raw, t_vals, rays_d)  # [batchsize]

        elif self.m == 'pga' or self.m == 'pgap':
            # pga's GWRFRayTracing already aggregates along sample/chunk dims:
            #   network output → [batchsize, output_dim=1]. Skip raw2outputs.
            out = self.network_fn(pts, view, tx)
            if isinstance(out, tuple):
                out = out[0]
            receive_ss = out.view(out.shape[0], -1).squeeze(-1)  # [batchsize]

        else:
            # Run network and compute outputs
            raw = self.network_fn(pts, view, tx)    # [batchsize, n_samples, 4]
            receive_ss = self.raw2outputs(raw, t_vals, rays_d)  # [batchsize]

            # with torch.enable_grad():
            #     imp_all, splits = compute_imp_scores_multi(self.network_fn, pts, view, tx)
            #     print('finish compute importance scores')
            #     log_steps = np.unique(
            #         np.concatenate([
            #             [0],
            #             np.logspace(0, np.log10(576), num=18, dtype=int),
            #             [576]
            #         ])
            #     )
            #     steps = sorted(set(log_steps) | set(int(p*576) for p in np.linspace(0,1,21)))
            #     _, morf_curve, lerf_curve = compute_morf_lerf_multi(self.network_fn, pts, view, tx, imp_all, splits, steps=steps)
            #     print('finish compute morf and lerf')
            #     steps = list(range(len(morf_curve)))

            #     plt.figure(figsize=(8, 6))
            #     plt.rcParams['pdf.fonttype'] = 42
            #     plt.rcParams['font.size'] = 16
            #     plt.plot(steps, morf_curve, marker='o', linestyle='-', label='MoRF')
            #     plt.plot(steps, lerf_curve, marker='s', linestyle='--', label='LeRF')

            #     plt.xlabel('Perturbation Step', fontsize=18)
            #     plt.ylabel('MSE from Original Output', fontsize=18)
            #     plt.grid(True)
            #     plt.legend()

            #     plt.tight_layout()
            #     plt.savefig(os.path.join(logdir, expname, 'importance', f'exp_{j}.pdf'), format='pdf', bbox_inches='tight')
            #     plt.close()


            # if not self.network_fn.training:
            #     # salient_map = compute_saliency_map(self.network_fn, (pts, view, tx), pts.shape[0], target_layer=self.network_fn.attenuation_PW_layer[-1])
            #     jacobian = compute_layer_jacobian(self.network_fn, (pts, view, tx), self.network_fn.attenuation_PW_layer[-1]).abs().mean(dim=0).cpu().detach().numpy()
            # else:
            #     salient_map = None
            #     jacobian = None

        return receive_ss, (None, None) #, att, sig



    def raw2outputs(self, raw, r_vals, rays_d):
        """Transforms model's predictions to semantically meaningful values. (core part)

        Parameters
        ----------
        raw : [batchsize, n_samples, 4]. Prediction from model.
        r_vals : [batchsize, n_samples]. Integration distance.
        rays_d : [batchsize, 3]. Direction of each ray

        Return:
        ----------
        receive_signal : [batchsize]. abs(singal of each ray)
        """

        raw2alpha = lambda raw, dists: 1.-torch.exp(-raw*dists)  # absorption or attenuation of each sample
        # raw2phase = lambda raw, dists: torch.exp(1j*raw*dists)
        raw2phase = lambda raw, dists: raw*dists # phase attenuation coefficient

        dists = r_vals[...,1:] - r_vals[...,:-1]
        dists = torch.cat([dists, torch.Tensor([1e10]).cuda().expand(dists[...,:1].shape)], -1)  # [N_rays, N_samples]
        dists = dists * torch.norm(rays_d[...,None,:], dim=-1)

        att_a, att_p, s_a, s_p = raw[...,0], raw[...,1], raw[...,2], raw[...,3]    # [N_rays, N_samples]
        att_p, s_p = torch.sigmoid(att_p)*np.pi*2, torch.sigmoid(s_p)*np.pi*2
        att_a, s_a = abs(F.leaky_relu(att_a)), abs(F.leaky_relu(s_a))
        # att_a, s_a = torch.sigmoid(att_a), torch.sigmoid(s_a)

        alpha = raw2alpha(att_a, dists)  # [N_rays, N_samples]
        phase = raw2phase(att_p, dists)

        att_i = torch.cumprod(torch.cat([torch.ones((alpha.shape[0], 1)).cuda(), 1.-alpha + 1e-10], -1), -1)[:, :-1]  # Accumulative Attenuation
        path = torch.cat([r_vals[...,1:], torch.Tensor([1e10]).cuda().expand(r_vals[...,:1].shape)], -1)
        path_loss = 0.025 / path
        # phase_i = torch.cumprod(torch.cat([torch.ones((alpha.shape[0], 1)), phase], -1), -1)[:, :-1]
        phase_i = torch.cumsum(torch.cat([torch.ones((alpha.shape[0], 1)).cuda(), phase], -1), -1)[:, :-1] # Cumulative Phase, uses + because it operates in the exponent
        phase_i = torch.exp(1j*phase_i)    # [N_rays, N_samples]
        receive_signal = torch.sum(s_a*torch.exp(1j*s_p)*att_i*phase_i*path_loss, -1)  # [N_rays], s_a and s_p are the source amplitude and source phase of the n-th sample point
        receive_signal = abs(receive_signal)

        return receive_signal




class Renderer_RSSI(Renderer):
    """Renderer for RSSI (integral from all directions)
    """

    def __init__(self, networks_fn, **kwargs) -> None:
        """
        Parameters
        -----------------
        near : float. The near bound of the rays
        far : float. The far bound of the rays
        n_samples: int. num of samples per ray
        """
        super().__init__(networks_fn, **kwargs)


    def render_rssi(self, tx, rays_o, rays_d):
        """render the RSSI for each gateway. To avoid OOM, we split the rays into chunks

        Parameters
        ----------
        tx: tensor. [batchsize, 3]. The position of the transmitter
        rays_o : tensor. [batchsize, 3]. The origin of rays
        rays_d : tensor. [batchsize, 9x36x3]. The direction of rays
        """

        batchsize, _ = tx.shape
        rays_d = torch.reshape(rays_d, (batchsize, -1, 3))    # [batchsize, 9x36, 3]
        chunks = 36
        chunks_num = 36 // chunks
        rays_o_chunk = rays_o.expand(chunks, -1, -1).permute(1,0,2) #[bs, cks, 3]
        tags_chunk = tx.expand(chunks, -1, -1).permute(1,0,2)        #[bs, cks, 3]
        recv_signal = torch.zeros((batchsize, 1)).cuda()
        loss_dict = {
            'helmholtz': 0.0,
            'diffraction': 0.0
        }
        for i in range(chunks_num):
            rays_d_chunk = rays_d[:,i*chunks:(i+1)*chunks, :]  # [bs, cks, 3]
            pts, t_vals = self.sample_points_original(rays_o_chunk, rays_d_chunk) # [bs, cks, pts, 3]
            rays_o_chunk = rays_o_chunk.unsqueeze(-2).expand(pts.shape)
            views_chunk = rays_d_chunk[..., None, :].expand(pts.shape)  # [bs, cks, pts, 3]
            tx_chunk = tags_chunk[..., None, :].expand(pts.shape)  # [bs, cks, pts, 3]

            # Run network and compute outputs
            if self.m == 'vae':
                # raw_coarse = self.coarse_network(pts, views_chunk, tx_chunk)
                # weight = raw_coarse[..., -1]
                # dists = t_vals[..., 1:] - t_vals[..., :-1]
                # dists = torch.cat([dists, 1e-10 * torch.ones_like(dists[..., :1])], dim=-1)
                # # z_vals = z_vals.expand(list(rays_o.shape[:-1]) + [n_samples])
                # alpha = 1.0-torch.exp(-nn.functional.relu(weight) * dists)
                # weights = alpha * self.cumprod_exclusive((1. - alpha) + 1e-10, dim = 2)
                # assert torch.all(weights) !=0, f'weight == 0'
                # pts, t_vals, rays_o_chunk, rays_d_chunk = sample_hierarchical(rays_o_chunk, rays_d_chunk, t_vals, weights, self.n_samples)
                raw, loss = self.network_fn(pts, views_chunk, rays_o_chunk, tx_chunk)    # [batchsize, chunks, n_samples, 4]
                assert not torch.isnan(loss), f'Loss NaN'
                recv_signal_chunks = self.raw2outputs_signal(raw, t_vals, rays_d_chunk)  # [bs]
                recv_signal += recv_signal_chunks 
            else:
                raw, pinn_in, pinn_out = self.network_fn(pts, views_chunk, tx_chunk)
                # if self.network_fn.training:
                #     loss_dict['helmholtz'] += helmholtz_residual_loss(self.network_fn.fusion_layer, pinn_in, 2 * np.pi / 0.125)
                #     loss_dict['diffraction'] += diffraction_loss(raw, rays_o)
                if self.m != 'pga' and self.m != 'pgap':
                    raw = self.raw2outputs_signal(raw, t_vals, rays_d_chunk)  # [bs]
                    recv_signal += raw
                else:
                    recv_signal = recv_signal + raw               

        return recv_signal, loss_dict   # [batchsize,]
    


    def raw2outputs_signal(self, raw, r_vals, rays_d):
        """Transforms model's predictions to semantically meaningful values.

        Parameters
        ----------
        raw : [batchsize, chunks,n_samples,  4]. Prediction from model.
        r_vals : [batchsize, chunks, n_samples]. Integration distance.
        rays_d : [batchsize,chunks, 3]. Direction of each ray

        Return:
        ----------
        receive_signal : [batchsize]. abs(singal of each ray)
        """
        wavelength = sc.c / 2.4e9 # wavelength of the ray received by a 2.4GHz antenna
        # raw2alpha = lambda raw, dists: 1.-torch.exp(-raw*dists)
        # raw2phase = lambda raw, dists: torch.exp(1j*raw*dists)
        raw2phase = lambda raw, dists: raw + 2*np.pi*dists/wavelength # phase = wavenumber * distance
        raw2amp = lambda raw, dists: -raw*dists

        dists = r_vals[...,1:] - r_vals[...,:-1]
        dists = torch.cat([dists, torch.Tensor([1e10]).cuda().expand(dists[...,:1].shape)], -1)  # [batchsize, chunks, n_samples]
        dists = dists * torch.norm(rays_d[...,None,:], dim=-1)  # [batchsize,chunks, n_samples, 3].


        raw = raw.view(*dists.shape, -1)

        att_a, att_p, s_a, s_p = raw[...,0], raw[...,1], raw[...,2], raw[...,3]    # [batchsize,chunks, N_samples]
        att_p, s_p = torch.sigmoid(att_p)*np.pi*2-np.pi, torch.sigmoid(s_p)*np.pi*2-np.pi
        att_a, s_a = abs(F.leaky_relu(att_a)), abs(F.leaky_relu(s_a))

        amp = raw2amp(att_a, dists)  # [batchsize,chunks, N_samples]
        phase = raw2phase(att_p, dists)

        # att_i = torch.cumprod(torch.cat([torch.ones((al_shape[:-1], 1)), 1.-alpha + 1e-10], -1), -1)[:, :-1]
        # phase_i = torch.cumprod(torch.cat([torch.ones((alpha.shape[0], 1)), phase], -1), -1)[:, :-1]
        amp_i = torch.exp(torch.cumsum(amp, -1))            # [batchsize,chunks, N_samples]
        phase_i = torch.exp(1j*torch.cumsum(phase, -1))                # [batchsize,chunks, N_samples]

        recv_signal = torch.sum(s_a*torch.exp(1j*s_p)*amp_i*phase_i, -1)  # integral along line [batchsize,chunks]
        recv_signal = torch.sum(recv_signal, -1, keepdim=True)   # integral along direction [batchsize,]

        return abs(recv_signal)




class Renderer_CSI(Renderer):
    """Renderer for CSI (integral from all directions)
    """

    def __init__(self, networks_fn, **kwargs) -> None:
        """
        Parameters
        -----------------
        near : float. The near bound of the rays
        far : float. The far bound of the rays
        n_samples: int. num of samples per ray
        """
        super().__init__(networks_fn, **kwargs)



    def render_csi(self, uplink_t, rays_o, rays_d):
        """render the RSSI for each gateway.

        Parameters
        ----------
        uplink: tensor. [batchsize, 52]. The uplink CSI (26 real + 26 imag)
        rays_o : tensor. [batchsize, 3]. The origin of rays
        rays_d : tensor. [batchsize, 9x36x3]. The direction of rays
        """
        is_training = self.network_fn.training

        rays_ori, rays_d_ori = rays_o.clone(), rays_d.clone()
        rays_d = rearrange(rays_d, 'b (v d) -> b v d', d=3)    # [bs, 9x36, 3]
        batchsize, viewsize, _ = rays_d.shape
        rays_ori = rays_o.clone()
        
        rays_o = repeat(rays_o, 'b d -> b v d', v=viewsize) #[bs, 9x36, 3]


        
        uplink = repeat(uplink_t, 'b d -> b v d', v=viewsize)        #[bs, 9x36, 52]
        pts, t_vals = self.sample_points_original(rays_o, rays_d) # [bs, 9x36, pts, 3], sample point; steps [64, 324, 32], can be understood as sampling pts points along one direction
        views = repeat(rays_d, 'b v d -> b v p d', p=self.n_samples)  # [bs, 9x36, pts, 3]
        uplink_o = repeat(uplink, 'b v d -> b v p d', p=self.n_samples)  # [bs, cks, pts, 52]


        # Run network and compute outputs
        if self.m == 'mlpvae':
            # raw_coarse = self.coarse_network(pts, views, uplink)
            # weight = raw_coarse[..., -1]
            # # z_vals = z_vals.expand(list(rays_o.shape[:-1]) + [n_samples])
            # alpha = 1.0-torch.exp(-nn.functional.relu(weight) * t_vals)
            # weights = alpha * self.cumprod_exclusive((1. - alpha) + 1e-10, dim = 2)
            # assert torch.all(weights) !=0, f'weight == 0'
            # pts, t_vals, rays_o, rays_d = sample_hierarchical(rays_o, rays_d, t_vals, weights, self.n_samples)
            raw, loss = self.network_fn(pts, views, uplink, is_embeded=[True, True, False])    # [batchsize, chunks, n_samples, 4]
            assert not torch.isnan(loss), f'Loss NaN'
            recv_signal = self.raw2outputs_signal(raw, t_vals, rays_d)  # [bs]
        else:
            # for i, block in enumerate(self.network_fn.signal_PW_layer):
            #     if isinstance(block, ResRePUBlock):
            #         weight = block.fc.weight.detach().cpu()
            #         total = weight.numel()
            #         num_small = (weight.abs() < 1e-2).sum().item()
            #         prune_ratio = num_small / total

            #         prune.l1_unstructured(block.fc, name='weight', amount=prune_ratio)
            #         prune.remove(block.fc, 'weight')
            loss_dict = {
                'helmholtz': 0.0,
                'diffraction': 0.0
            }
            total_params = sum((p != 0).sum().item() for p in self.network_fn.parameters() if p.requires_grad)
            # print("Total number of parameters after pruning: %s", total_params)
            # for i, block in enumerate(self.network_fn.signal_PW_layer):
            #     for name, params in block.named_parameters():
            #         if 'fc' in name:
            #              l1_loss += torch.norm(params, p=1)
            raw, pinn_in, pinn_out = self.network_fn(pts, views, uplink_o, is_embeded=[False, True, True]) 
            # if self.network_fn.training:
            #     loss_dict['helmholtz'] += helmholtz_residual_loss(self.network_fn.fusion_layer, pinn_in, 2 * np.pi / 0.125)
            #     loss_dict['diffraction'] += diffraction_loss_csi(raw, rays_ori)   # [batchsize, 9x36, pts, 4(104)]

            
            # if not self.network_fn.training:
            #     salient_map = compute_saliency_map_csi(self.network_fn, (pts, views, uplink_o), pts.shape, target_layer=self.network_fn.attenuation_PW_layer[-1])
            # else:
            #     salient_map = 0.0
            if self.m != 'pga' and self.m != 'pgap':
                raw, f = self.raw2outputs_signal(raw, t_vals, rays_d)  # [bs, 26]
            try:
                if torch.any(torch.isnan(raw)) or torch.any(torch.isinf(raw)):
                    raise ValueError("Raw signal is NaN/inf. Stopping training or taking corrective action.")
            except ValueError as e:
                print(e)
                exit(0)

        return raw, loss_dict
    

    def raw2outputs_signal(self, raw, r_vals, rays_d, mask=True):
        """Transforms model's predictions to semantically meaningful values.

        Parameters
        ----------
        raw : [batchsize, chunks,n_samples,  104]. Prediction from model.
        r_vals : [batchsize, chunks, n_samples]. Integration distance.
        rays_d : [batchsize,chunks, 3]. Direction of each ray

        Return:
        ----------
        receive_signal : [batchsize, 26]. OFDM singal of each ray
        """
        wavelength = sc.c / 2.4e9
        # raw2alpha = lambda raw, dists: 1.-torch.exp(-raw*dists)
        # raw2phase = lambda raw, dists: torch.exp(1j*raw*dists)
        raw2phase = lambda raw, dists: raw + 2*np.pi*dists/wavelength
        raw2amp = lambda raw, dists: -raw*dists

        dists = r_vals[...,1:] - r_vals[...,:-1]
        dists = torch.cat([dists, torch.Tensor([1e10]).cuda().expand(dists[...,:1].shape)], -1)  # [batchsize, chunks, n_samples]
        dists = dists * torch.norm(rays_d[...,None,:], dim=-1)  # [batchsize,chunks, n_samples, 3].[324,1] * [324,32]
        if mask is not True:
            out = torch.zeros(mask.shape + (raw.shape[-1],), dtype=raw.dtype, device=raw.device)
            out[mask] = raw
        else:
            out = raw

        att_a, att_p, s_a, s_p = out[...,:26], out[...,26:52], out[...,52:78], out[...,78:104]    # [batchsize,chunks, N_samples]
        att_p, s_p = torch.sigmoid(att_p)*np.pi*2-np.pi, torch.sigmoid(s_p)*np.pi*2-np.pi
        att_a, s_a = abs(F.leaky_relu(att_a)), abs(F.leaky_relu(s_a))

        dists = dists.unsqueeze(-1)

        amp = raw2amp(att_a, dists)  # [batchsize,chunks, N_samples, 26]
        phase = raw2phase(att_p, dists)

        # att_i = torch.cumprod(torch.cat([torch.ones((al_shape[:-1], 1)), 1.-alpha + 1e-10], -1), -1)[:, :-1]
        # phase_i = torch.cumprod(torch.cat([torch.ones((alpha.shape[0], 1)), phase], -1), -1)[:, :-1]
        amp_i = torch.exp(torch.cumsum(amp, -2))            # [batchsize,chunks, N_samples, 26]
        phase_i = torch.exp(1j*torch.cumsum(phase, -2))                # [batchsize,chunks, N_samples 26]
        

        recv_signal = torch.sum(s_a*torch.exp(1j*s_p)*amp_i*phase_i, -2)  # integral along line [batchsize,chunks,26]
        recv_signal = torch.sum(recv_signal, -2)   # integral along direction [batchsize, 26]

        return recv_signal
    




renderer_dict = {"spectrum": Renderer_spectrum, "rssi": Renderer_RSSI, "csi": Renderer_CSI}