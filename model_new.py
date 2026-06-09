# -*- coding: utf-8 -*-
"""NeRF2 NN model
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Optional, Sequence, Union

from gatr.interface.translation import embed_translation
from powermlp import PowerMLP, ResRePUBlock
from performer_pytorch import SelfAttention, Performer, CrossAttention

from pos_enc import *
from gatr import GATr, SelfAttentionConfig, MLPConfig
from gatr.interface import embed_point, extract_scalar, extract_point

# Misc
img2mse = lambda x, y : torch.mean((x - y) ** 2)
img2me = lambda x, y : torch.mean(abs(x - y))
sig2mse = lambda x, y : torch.mean((x - y) ** 2)
csi2snr = lambda x, y: -10 * torch.log10(
    torch.norm(x - y, dim=(1, 2)) ** 2 /
    torch.norm(y, dim=(1, 2)) ** 2
)
csi2nmse = lambda x, y: torch.norm(x - y, dim=(1, 2))**2 / torch.norm(y, dim=(1, 2))**2
criterion = nn.BCELoss()
MSE_Loss = nn.MSELoss(reduction='mean')
csi_mse = lambda x, y: torch.mean(
    torch.abs(x - y)**2,
    dim=(1, 2)
)

def compute_pluecker_coords(ray_o: torch.Tensor, ray_d: torch.Tensor) -> torch.Tensor:
    """
    Compute Plücker coordinates from origin ray_o and direction ray_d.

    Inputs:
        ray_o: [B, C, S, 3]
        ray_d: [B, C, S, 3]

    Output:
        pluecker: [B, C, S, 6] → [v, o × v]
    """
    # v = ray_d
    v = ray_d
    # m = o × v
    m = torch.cross(ray_o, ray_d, dim=-1)
    return torch.cat([v, m], dim=-1)  # [B, C, S, 6]



class CustomSequential(nn.Module):
    def __init__(self, layer1, layer2):
        super().__init__()
        self.layer1 = layer1  # takes two inputs
        self.layer2 = layer2  # takes the output of layer1

    def forward(self, x, extra_input):
        out = self.layer1(x, extra_input)  # two inputs
        out = self.layer2(out)             # one input
        return out

class TanhSoftplus(nn.Module):
    def __init__(self, alpha=0.2, beta=1.0, gamma=1.0):
        """
        Combination of tanh + softplus activation functions
        f(x) = 0.5 * x * (1 + tanh(beta * x)) + alpha * softplus(gamma * x)
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, x):
        tanh_term = 0.5 * x * (1 + torch.tanh(self.beta * x))
        softplus_term = self.alpha * F.softplus(self.gamma * x)
        return tanh_term + softplus_term


class CLSWithPosEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # learnable CLS scaling parameters
        self.cls_scale = nn.Parameter(torch.ones(1))
        self.cls_shift = nn.Parameter(torch.zeros(1)) 

    def forward(self, cls, pos_embed):
        """
        Args:
            cls: [B, 1, D]  # dynamically generated CLS token
            pos_embed: [B, N, D]  # positional encoding (e.g. sin/cos or learnable positional encoding)
        Returns:
            torch.cat([cls, pos_embed], dim=1)  # [B, N+1, D]
        """
        # 1. Normalize the CLS (without affecting gradients)
        # eps bumped 1e-6 → 1e-3: with chunks=1 (RFID per-ray batches) cls can
        # collapse late in training, making cls_std ≪ 1e-6 and blowing up the
        # division → NaN cascade through the forward pass.
        cls_mean = cls.mean()
        cls_std = cls.std()
        normed_cls = (cls - cls_mean) / (cls_std + 1e-3)
        
        # 2. Learnable scaling (let the model decide the strength of the CLS)
        adapted_cls = normed_cls * self.cls_scale + self.cls_shift
        # print(f"Debug - adapted_cls mean: {adapted_cls.mean():.6f}, adapted_cls std: {adapted_cls.std():.6f}, adapted_cls min: {adapted_cls.min():.6f}, adapted_cls max: {adapted_cls.max():.6f}")
        
        # 3. Directly concatenate the positional encoding (without modifying pos_embed)
        return torch.cat([adapted_cls, pos_embed], dim=1)
        

def loss_function(recon_x, x, mu, logvar):
    # Binary Cross-Entropy Loss
    BCE = nn.functional.binary_cross_entropy_with_logits(recon_x, x, reduction='sum')
    # Kullback-Leibler Divergence
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

class LearnableEncoding(nn.Module):
    def __init__(self, num_features, num_encoding_functions):
        super().__init__()
        self.encoding = nn.Parameter(torch.randn(num_features, num_encoding_functions))

    def forward(self, x):
        # Suitable for more complex cases, e.g. when the data contains many zero values
        return torch.matmul(x, self.encoding)
    
class CLSEncoder(nn.Module):
    def __init__(self, in_mv_channels, out_mv_channels, hidden_mv_channels, in_s_channels, out_s_channels, hidden_s_channels, num_blocks):
        super().__init__()
        self.in_s_channels = in_s_channels
        self.gatr = GATr(
            in_mv_channels=in_mv_channels,
            out_mv_channels=out_mv_channels,
            hidden_mv_channels=hidden_mv_channels,
            in_s_channels=in_s_channels,
            out_s_channels=out_s_channels,
            hidden_s_channels=hidden_s_channels,
            num_blocks=num_blocks,
            attention=SelfAttentionConfig(),
            mlp=MLPConfig(),
        )
        if in_s_channels:
            self.cls_proj = nn.Linear(16*2, 16)
        else:
            self.cls_proj = nn.Linear(16*3, 16)

    def forward(self, pts, view, tx):

        B, C, S, _ = pts.shape
        pts = pts.contiguous().view(B, C*S, -1)
        embedded_points = embed_point(pts).unsqueeze(-2).contiguous()
        view = view.contiguous().view(B, C*S, -1)
        embedded_views = embed_translation(view).unsqueeze(-2).contiguous()
        
        if self.in_s_channels:
            x = torch.cat([embedded_points, embedded_views], dim=-1)
            x = self.cls_proj(x)
            x, _ = self.gatr(x, tx)
        else:
            tx = tx.contiguous().view(B, C*S, -1)
            embedded_tx = embed_point(tx).unsqueeze(-2)
            x = torch.cat([embedded_points, embedded_views, embedded_tx], dim=-1)
            x = self.cls_proj(x)
            x, _ = self.gatr(x)
        x = extract_scalar(x)
        x = torch.mean(x, dim=(-3, -1))

        return x.unsqueeze(-2)
    
class FiLMLayer(nn.Module):
    def __init__(self, cond_dim, feat_dim, hidden_dim=64):
        super().__init__()
        self.gamma_mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feat_dim)
        )
        self.beta_mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feat_dim)
        )
        nn.init.xavier_uniform_(self.gamma_mlp[0].weight)
        nn.init.xavier_uniform_(self.beta_mlp[0].weight)
        nn.init.zeros_(self.gamma_mlp[0].bias)
        nn.init.zeros_(self.beta_mlp[0].bias)
        nn.init.xavier_uniform_(self.gamma_mlp[2].weight)
        nn.init.xavier_uniform_(self.beta_mlp[2].weight)
        nn.init.zeros_(self.gamma_mlp[2].bias)
        nn.init.zeros_(self.beta_mlp[2].bias)

    def forward(self, feature, cond):
        """
        feature: [B, N, Df]
        cond:    [B, N, Dc]
        """
        gamma = self.gamma_mlp(cond)   # [B, N, Df]
        beta = self.beta_mlp(cond)     # [B, N, Df]
        return gamma * feature + beta  # [B, N, Df]

        
class GWRFRayTracing(nn.Module):
    """
    Optimized ray tracing with efficient attention and attention-based pooling.

    Supports two input modes:
      Mode 1:
        raw    : [B, C, S, D]
      Mode 2 (no chunks):
        raw    : [B, S, D]

    Output:
      receive_signal : [B, C] or [B]
    """
    def __init__(self, D, heads=10, hidden_dim=240, output_dim=2, n_samples=64, chunks=None):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.scale = self.head_dim ** -0.5
        self.output_dim = output_dim
        self.n_samples = n_samples
        self.chunks = chunks

        # Input projection to higher dimension
        self.input_proj = nn.Linear(D, hidden_dim)

        # Efficient attention
        self.self_attention = Performer(
            dim=hidden_dim,
            heads=heads,
            depth=1,
            dim_head=hidden_dim//10,
            causal=False
        )

        self.mlp_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim // 2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        nn.init.xavier_uniform_(self.mlp_head[0].weight)
        nn.init.zeros_(self.mlp_head[0].bias)        # explicitly initialize bias to 0 (recommended practice)

        nn.init.xavier_uniform_(self.mlp_head[4].weight)
        nn.init.zeros_(self.mlp_head[4].bias) 

        # self.attn_global = Performer(
        #     dim=hidden_dim,
        #     heads=heads,
        #     depth=1,
        #     dim_head=hidden_dim//10,
        #     causal=False
        # )
        self.temperature = nn.Parameter(torch.ones(1) * 1.0)
        # initialize to the standard value, but allow learning
        self.scale = nn.Parameter(torch.tensor(self.head_dim ** -0.5))

        # +1 to cover the prepended CLS index; lower-bounded at 1024 so the
        # existing `seq_len > 1024 → % 1024` fallback keeps working unchanged.
        self.pos_emb = nn.Embedding(max(n_samples * chunks + 1, 1024), hidden_dim)

        # for m in self.proj:
        #     if isinstance(m, nn.Linear):
        #         nn.init.kaiming_normal_(m.weight)

    def forward(self, raw):
        # Determine input mode
        if raw.dim() == 4:
            B, C, S, D = raw.shape
            x = raw.view(B, C * S, D)
        else:
            B, S, D = raw.shape
            x = raw  # [B, S, D]
        x = self.input_proj(x)

        # Fix the positional encoding index out-of-bounds issue
        seq_len = x.size(1)
        if seq_len > 1024:
            # If the sequence length exceeds 1024, use modulo arithmetic
            idx = torch.arange(seq_len, device=x.device)[None, :] % 1024
        else:
            idx = torch.arange(seq_len, device=x.device)[None, :]

        pos_emb = self.pos_emb(idx)
        x = x + pos_emb
        cls_token = x[:, 0, :]
        voxels_tokens = x[:, 1:, :]

        v_casual = self.self_attention(voxels_tokens)
        v_casual_reshaped = v_casual.view(B, self.chunks, self.n_samples, -1)
        chunk_features = v_casual_reshaped.mean(dim=2)
        attention_scores = torch.einsum('bc,bcd->bd', cls_token, chunk_features.transpose(1,2))
        # NaN root-cause fix: self.scale and self.temperature are learnable
        # Parameters subject to weight_decay, which drives their product toward 0
        # over training (~iter 7200 on RFID). The division's backward is
        # -num/denom**2, so denom→0 yields NaN gradients (confirmed via anomaly
        # detection: DivBackward0 at this line). Floor the denominator magnitude
        # so the backward stays bounded; init product is ~0.2, so a 1e-2 floor
        # only engages after ~20x decay and never changes healthy-regime behavior.
        denom = self.scale * self.temperature
        denom = torch.where(denom.abs() < 1e-2,
                            torch.full_like(denom, 1e-2) * torch.where(denom < 0, -1.0, 1.0),
                            denom)
        attention_weights = F.softmax(attention_scores / denom, dim=-1)  # [B, chunks]
        
        # weighted pooling
        weighted_output = torch.einsum('bc,bcd->bd', attention_weights, chunk_features)  # [B, hidden_dim]

        # final prediction
        output = self.mlp_head(torch.cat([cls_token, weighted_output], dim=-1))
        # tokens = torch.cat([cls_token, v_casual], dim=1)
        # # tokens = self.attn_global(tokens)
        # global_tokens, local_tokens = tokens[:, 0, :], tokens[:, 1:, :]
        # local_tokens = local_tokens.view(B, self.chunks, self.n_samples, -1).mean(dim=-2)
        # gates = torch.sigmoid((local_tokens * global_tokens.unsqueeze(1)).sum(dim=-1, keepdim=True))
        # weighted_rays = local_tokens * gates
        # pooled = weighted_rays.sum(dim=1)
        # output = self.mlp_head(torch.cat([global_tokens, pooled], dim=-1))
        

        return output


class GWRFOriRayTracing(nn.Module):
    """
    Optimized ray tracing with efficient attention and attention-based pooling.

    Supports two input modes:
      Mode 1:
        raw    : [B, C, S, D]
      Mode 2 (no chunks):
        raw    : [B, S, D]

    Output:
      receive_signal : [B, C] or [B]
    """
    def __init__(self, D, heads=10, hidden_dim=240, output_dim=2, n_samples=64, chunks=None):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.scale = self.head_dim ** -0.5
        self.output_dim = output_dim
        self.n_samples = n_samples
        self.chunks = chunks
        self.input_proj = nn.Linear(D, hidden_dim)


        # Efficient attention
        self.self_attention = Performer(
            dim=hidden_dim * 3 // 2,
            heads=heads,
            depth=1,
            dim_head=hidden_dim//10,
            causal=False
        )

        self.mlp_head = nn.Sequential(
            nn.Linear(hidden_dim * 3 // 2, hidden_dim // 2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim // 2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        nn.init.xavier_uniform_(self.mlp_head[0].weight)
        nn.init.zeros_(self.mlp_head[0].bias)        # explicitly initialize bias to 0 (recommended practice)

        nn.init.xavier_uniform_(self.mlp_head[4].weight)
        nn.init.zeros_(self.mlp_head[4].bias) 

        # self.attn_global = Performer(
        #     dim=hidden_dim,
        #     heads=heads,
        #     depth=1,
        #     dim_head=hidden_dim//10,
        #     causal=False
        # )

        # for m in self.proj:
        #     if isinstance(m, nn.Linear):
        #         nn.init.kaiming_normal_(m.weight)

    def forward(self, raw):
        # Determine input mode
        if raw.dim() == 4:
            B, C, S, D = raw.shape
            x = raw.view(B, C * S, D)
        else:
            B, S, D = raw.shape
            x = raw  # [B, S, D]
        
        voxels_tokens = x[:, 1:, :]
        voxels_tokens = self.self_attention(voxels_tokens)
        voxels_tokens = self.mlp_head(voxels_tokens).view(B, self.chunks, self.n_samples, -1)
        output = voxels_tokens.mean(dim=2).sum(dim=1)



        # tokens = torch.cat([cls_token, v_casual], dim=1)
        # # tokens = self.attn_global(tokens)
        # global_tokens, local_tokens = tokens[:, 0, :], tokens[:, 1:, :]
        # local_tokens = local_tokens.view(B, self.chunks, self.n_samples, -1).mean(dim=-2)
        # gates = torch.sigmoid((local_tokens * global_tokens.unsqueeze(1)).sum(dim=-1, keepdim=True))
        # weighted_rays = local_tokens * gates
        # pooled = weighted_rays.sum(dim=1)
        # output = self.mlp_head(torch.cat([global_tokens, pooled], dim=-1))
        

        return output

class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(F_int)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(F_int)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.leaky_relu = nn.LeakyReLU()

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.leaky_relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi
    
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)
    

class PyramidPooling(nn.Module):
    def __init__(self, in_channels, pool_sizes):
        super(PyramidPooling, self).__init__()
        self.pools = nn.ModuleList([nn.AdaptiveAvgPool2d(output_size=(size, size)) for size in pool_sizes])
        self.convs = nn.ModuleList([nn.Conv2d(in_channels, in_channels // len(pool_sizes), kernel_size=1) for _ in pool_sizes])
        self.out_conv = nn.Conv2d(in_channels * 2, in_channels, kernel_size=1)

    def forward(self, x):
        features = [x]
        for pool, conv in zip(self.pools, self.convs):
            p = pool(x)
            p = conv(p)
            p = F.interpolate(p, size=x.shape[2:], mode='bilinear', align_corners=False)
            features.append(p)
        x = torch.cat(features, dim=1)
        x = self.out_conv(x)
        return x
    


class UNet2(nn.Module):
    def __init__(self, in_channels, out_channels, base_channels=64, pool_size=[1,2]):
        super(UNet2, self).__init__()
        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = DoubleConv(base_channels, 2*base_channels)
        self.down2 = DoubleConv(2*base_channels, 4*base_channels)
        self.down3 = DoubleConv(4*base_channels, 8*base_channels)
        
        self.up1 = nn.ConvTranspose2d(8*base_channels, 4*base_channels, kernel_size=2, stride=2)
        self.att1 = AttentionGate(4*base_channels, 4*base_channels, 2*base_channels)
        self.upconv1 = DoubleConv(8*base_channels, 4*base_channels)
        
        self.up2 = nn.ConvTranspose2d(4*base_channels, 2*base_channels, kernel_size=2, stride=2)
        self.att2 = AttentionGate(2*base_channels, 2*base_channels, base_channels)
        self.upconv2 = DoubleConv(4*base_channels, 2*base_channels)
        
        self.up3 = nn.ConvTranspose2d(2*base_channels, base_channels, kernel_size=2, stride=2)
        self.att3 = AttentionGate(base_channels, base_channels, base_channels//2)
        self.upconv3 = DoubleConv(2*base_channels, base_channels)

        self.outc = nn.Conv2d(base_channels, out_channels, kernel_size=1)
        self.ppm = PyramidPooling(4*base_channels, pool_size)

    def adaptive_pooling(self, x):
        _, _, h, w = x.size()
        pad_h = h % 2
        pad_w = w % 2
        if pad_h != 0 or pad_w != 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')
        return F.max_pool2d(x, kernel_size=2, stride=2)
    
    def crop_to_match(self, x1, x2):
        if x1.size(2) > x2.size(2):
            x1 = x1[:, :, :x2.size(2)]
        elif x2.size(2) > x1.size(2):
            x2 = x2[:, :, :x1.size(2)]
        return x1, x2
    



    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.adaptive_pooling(x1)
        x2 = self.down1(x2)
        x3 = self.adaptive_pooling(x2)
        x3 = self.down2(x3)
        # x4 = self.adaptive_pooling(x3)
        # x4 = self.down3(x4)

        x3 = self.ppm(x3)

        # x = self.up1(x4)

        # x, x3 = self.crop_to_match(x, x3)

        # x = self.att1(x, x3)
        # x = torch.cat([x, x3], dim=1)
        # x = self.upconv1(x)

        x = self.up2(x3)

        x, x2 = self.crop_to_match(x, x2)
        x = self.att2(x, x2)
        x = torch.cat([x, x2], dim=1)
        x = self.upconv2(x)

        x = self.up3(x)

        x, x1 = self.crop_to_match(x, x1)
        x = self.att3(x, x1)
        x = torch.cat([x, x1], dim=1)
        x = self.upconv3(x)

        x = self.outc(x)
        return x.permute(0, 2, 3, 1) 
    


class UNet(nn.Module):
    def __init__(self, in_channels, out_channels, base_channels=64, pool_size=[1,2]):
        super(UNet, self).__init__()
        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = DoubleConv(base_channels, 2*base_channels)
        self.down2 = DoubleConv(2*base_channels, 4*base_channels)
        self.down3 = DoubleConv(4*base_channels, 8*base_channels)
        
        self.up1 = nn.ConvTranspose2d(8*base_channels, 4*base_channels, kernel_size=2, stride=2)
        self.att1 = AttentionGate(4*base_channels, 4*base_channels, 2*base_channels)
        self.upconv1 = DoubleConv(8*base_channels, 4*base_channels)
        
        self.up2 = nn.ConvTranspose2d(4*base_channels, 2*base_channels, kernel_size=2, stride=2)
        self.att2 = AttentionGate(2*base_channels, 2*base_channels, base_channels)
        self.upconv2 = DoubleConv(4*base_channels, 2*base_channels)
        
        self.up3 = nn.ConvTranspose2d(2*base_channels, base_channels, kernel_size=2, stride=2)
        self.att3 = AttentionGate(base_channels, base_channels, base_channels//2)
        self.upconv3 = DoubleConv(2*base_channels, base_channels)

        self.outc = nn.Conv2d(base_channels, out_channels, kernel_size=1)
        self.ppm = PyramidPooling(8*base_channels, pool_size)

    def adaptive_pooling(self, x):
        _, _, h, w = x.size()
        pad_h = h % 2
        pad_w = w % 2
        if pad_h != 0 or pad_w != 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')
        return F.max_pool2d(x, kernel_size=2, stride=2)
    
    def crop_to_match(self, x1, x2):
        if x1.size(2) > x2.size(2):
            x1 = x1[:, :, :x2.size(2)]
        elif x2.size(2) > x1.size(2):
            x2 = x2[:, :, :x1.size(2)]
        if x1.size(3) > x2.size(3):
            x1 = x1[:, :, :, :x2.size(3)]
        elif x2.size(3) > x1.size(3):
            x2 = x2[:, :, :, :x1.size(3)]
        return x1, x2
    



    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.adaptive_pooling(x1)
        x2 = self.down1(x2)
        x3 = self.adaptive_pooling(x2)
        x3 = self.down2(x3)
        x4 = self.adaptive_pooling(x3)
        x4 = self.down3(x4)

        x4 = self.ppm(x4)

        x = self.up1(x4)

        x, x3 = self.crop_to_match(x, x3)

        x = self.att1(x, x3)
        x = torch.cat([x, x3], dim=1)
        x = self.upconv1(x)

        x = self.up2(x3)

        x, x2 = self.crop_to_match(x, x2)
        x = self.att2(x, x2)
        x = torch.cat([x, x2], dim=1)
        x = self.upconv2(x)

        x = self.up3(x)

        x, x1 = self.crop_to_match(x, x1)
        x = self.att3(x, x1)
        x = torch.cat([x, x1], dim=1)
        x = self.upconv3(x)

        x = self.outc(x)
        return x.permute(0, 2, 3, 1) 



class MLP(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, hidden_size3, output_size):
        super(MLP, self).__init__()
        
        # define the first layer
        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.bn1 = nn.BatchNorm1d(hidden_size1)
        self.dropout1 = nn.Dropout(0.25)

        # define the second layer
        self.fc2 = nn.Linear(hidden_size1, hidden_size2)
        self.bn2 = nn.BatchNorm1d(hidden_size2)
        self.dropout2 = nn.Dropout(0.25)

        # define the third layer
        self.fc3 = nn.Linear(hidden_size2, hidden_size3)
        self.bn3 = nn.BatchNorm1d(hidden_size3)
        self.dropout3 = nn.Dropout(0.25)

        self.fc4 = nn.Linear(hidden_size3, hidden_size3)
        self.bn4 = nn.BatchNorm1d(hidden_size3)
        self.dropout4 = nn.Dropout(0.25)

        # define the output layer
        self.fc5 = nn.Linear(hidden_size3, output_size)

    def forward(self, x):
        # through the first layer
        x = F.leaky_relu(self.bn1(self.fc1(x)))
        x = self.dropout1(x)

        # through the second layer
        x = F.leaky_relu(self.bn2(self.fc2(x)))
        x = self.dropout2(x)

        # through the third layer
        x = F.leaky_relu(self.bn3(self.fc3(x)))
        x = self.dropout3(x)

        x = F.leaky_relu(self.bn4(self.fc4(x)))
        x = self.dropout4(x)

        # output layer
        x = self.fc5(x)
        return x


class DoubleConv1D(nn.Module):
    """(convolution => [BN] => leaky_relu) * 2 in 1D"""
    def __init__(self, in_channels, out_channels):
        super(DoubleConv1D, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class AttentionGate1D(nn.Module):
    """ Attention Gate for 1D data """
    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate1D, self).__init__()
        self.W_g = nn.Sequential(nn.Conv1d(F_g, F_int, kernel_size=1, bias=False),
                                 nn.BatchNorm1d(F_int))
        self.W_x = nn.Sequential(nn.Conv1d(F_l, F_int, kernel_size=1, bias=False),
                                 nn.BatchNorm1d(F_int))
        self.psi = nn.Sequential(nn.Conv1d(F_int, 1, kernel_size=1, bias=False),
                                 nn.BatchNorm1d(1),
                                 nn.Sigmoid())

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = F.leaky_relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class UNet1D(nn.Module):
    def __init__(self, in_channels, out_channels, base_channels=64):
        super(UNet1D, self).__init__()
        self.inc = DoubleConv1D(in_channels, base_channels)
        self.down1 = DoubleConv1D(base_channels, 2*base_channels)
        self.down2 = DoubleConv1D(2*base_channels, 4*base_channels)
        self.down3 = DoubleConv1D(4*base_channels, 8*base_channels)
        
        self.up1 = nn.ConvTranspose1d(8*base_channels, 4*base_channels, kernel_size=2, stride=2)
        self.att1 = AttentionGate1D(4*base_channels, 4*base_channels, 2*base_channels)
        self.upconv1 = DoubleConv1D(8*base_channels, 4*base_channels)
        
        self.up2 = nn.ConvTranspose1d(4*base_channels, 2*base_channels, kernel_size=2, stride=2)
        self.att2 = AttentionGate1D(2*base_channels, 2*base_channels, base_channels)
        self.upconv2 = DoubleConv1D(4*base_channels, 2*base_channels)
        
        self.up3 = nn.ConvTranspose1d(2*base_channels, base_channels, kernel_size=2, stride=2)
        self.att3 = AttentionGate1D(base_channels, base_channels, base_channels//2)
        self.upconv3 = DoubleConv1D(2*base_channels, base_channels)

        self.outc = nn.Conv1d(base_channels, out_channels, kernel_size=1)

    def crop_to_match(self, x1, x2):
        if x1.size(2) > x2.size(2):
            x1 = x1[:, :, :x2.size(2)]
        elif x2.size(2) > x1.size(2):
            x2 = x2[:, :, :x1.size(2)]
        return x1, x2

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up1(x4)
        x, x3 = self.crop_to_match(x, x3)
        x = self.att1(x, x3)
        x = torch.cat([x, x3], dim=1)
        x = self.upconv1(x)

        x = self.up2(x)
        x, x2 = self.crop_to_match(x, x2)
        x = self.att2(x, x2)
        x = torch.cat([x, x2], dim=1)
        x = self.upconv2(x)

        x = self.up3(x)
        x, x1 = self.crop_to_match(x, x1)
        x = self.att3(x, x1)
        x = torch.cat([x, x1], dim=1)
        x = self.upconv3(x)

        x = self.outc(x)
        return x.permute(0, 2, 1)




class NeRF2(nn.Module):

    def __init__(self, D=2, W=240, skips=[4],
                 input_dims={'pts':16, 'view':16, 'tx':52},
                 multires = {'pts':50, 'view':50, 'tx':50},
                 is_embeded={'pts':True, 'view':True, 'tx':False},
                 attn_output_dims=2, sig_output_dims=2, n_samples=64, m='PPM', raw_dim=52, out_mv_channels=32,
                 chunks=None, pga_backbone='repu',
                ):
        """NeRF2 model

        Parameters
        ----------
        D : int, hidden layer number, default by 8
        W : int, Dimension per hidden layer, default by 256
        skip : list, skip layer index
        input_dims: dict, input dimensions
        multires: dict, log2 of max freq for position, view, and tx position positional encoding, i.e., (L-1)
        is_embeded : dict, whether to use positional encoding
        attn_output_dims : int, output dimension of attenuation
        sig_output_dims : int, output dimension of signal
        """

        super().__init__()
        self.skips = skips
        self.m = m
        
        # set positional encoding function
        if self.m != 'pga' and self.m != 'pgap':
            self.embed_pts_fn, input_pts_dim = get_embedder(multires['pts'], is_embeded['pts'], input_dims['pts'])
            self.embed_view_fn, input_view_dim = get_embedder(multires['view'], is_embeded['view'], input_dims['view'])
            self.embed_tx_fn, input_tx_dim = get_embedder(multires['tx'], is_embeded['tx'], input_dims['tx'])
            # self.embed_pts_fn = NeighborhoodAwarePositionalEncoding(pos_dim=input_dims['pts'], embed_dim=multires['pts'])
            # self.embed_view_fn = DirectionAttentionEncoding(dir_dim=input_dims['view'], embed_dim=multires['view'])
            # self.embed_tx_fn = ChannelAttentionEmbedding(channel_dim=input_dims['tx'], embed_dim=multires['view'])
            # self.embed_pts_fn1, input_pts_dim = get_embedder(4, is_embeded['pts'], input_dims['pts'])
            # self.embed_view_fn1, input_view_dim = get_embedder(4, is_embeded['view'], input_dims['view'])
            # self.embed_tx_fn1, input_tx_dim = get_embedder(1, is_embeded['tx'], input_dims['tx'])
        # input_pts_dim = self.embed_pts_fn.embed_dim
        # input_view_dim = self.embed_view_fn.embed_dim
        # input_tx_dim = self.embed_tx_fn.embed_dim
          

        else:
            
            self.embed_pts_fn, input_pts_dim = get_embedder(multires['pts'], is_embeded['pts'], input_dims['pts'])
            self.embed_view_fn, input_view_dim = get_embedder(multires['view'], is_embeded['view'], input_dims['view'])
            self.embed_tx_fn, input_tx_dim = get_embedder(multires['tx'], is_embeded['tx'], input_dims['tx']) 
            if input_dims['tx'] < 10:
                self.cls_encoder = CLSEncoder(
                    in_mv_channels=1,
                    out_mv_channels=input_pts_dim,
                    hidden_mv_channels=32,
                    in_s_channels=None,
                    out_s_channels=1,
                    hidden_s_channels=16,
                    num_blocks=1
                )
                _chunks_default = 36
                output_dim = 1
                self.cls_with_pos_embedding = CLSWithPosEmbedding(input_pts_dim)
                self.cls_with_pos_embedding = CLSWithPosEmbedding(input_view_dim)
                self.cls_with_pos_embedding = CLSWithPosEmbedding(input_tx_dim)
            else:
                self.cls_encoder = CLSEncoder(
                    in_mv_channels=1,
                    out_mv_channels=input_pts_dim,
                    hidden_mv_channels=32,
                    in_s_channels=52,
                    out_s_channels=1,
                    hidden_s_channels=16,
                    num_blocks=1
                )
                _chunks_default = 36 * 9
                output_dim = 52
                self.cls_with_pos_embedding = CLSWithPosEmbedding(input_pts_dim)
                # CSI (MIMO) only: the uplink stream (input_tx_dim) is left
                # un-embedded and therefore has a different feature width than
                # the CLS token (input_pts_dim). Project the CLS token to the
                # uplink width so it can be prepended to the tx token sequence.
                if input_tx_dim != input_pts_dim:
                    self.cls_tx_proj = nn.Linear(input_pts_dim, input_tx_dim)
            # Allow yaml to override the chunk count (e.g. RFID per-ray data → chunks=1)
            chunks = chunks if chunks is not None else _chunks_default
            self.chunks_override = chunks

        self.D = D
        self.dim_per_num = 8
        # self.pts_cls_attn = Performer(
        #     dim = input_pts_dim,
        #     heads = 1,
        #     depth = 1,
        #     dim_head = input_pts_dim,
        #     causal = False
        # )
        # self.view_cls_attn = Performer(
        #     dim = input_view_dim,
        #     heads = 1,
        #     depth = 1,
        #     dim_head = input_view_dim,
        #     causal = False
        # )
        # self.tx_cls_attn = Performer(   
        #     dim = input_tx_dim,
        #     heads = 1,  
        #     depth = 1,
        #     dim_head = input_tx_dim,
        #     causal = False
        # )

        ## attenuation network
        # self.attenuation_linears = nn.ModuleList(
        #     [nn.Linear(input_pts_dim, W)] +
        #     [nn.Linear(W, W) if i not in skips else nn.Linear(W + input_pts_dim, W)
        #      for i in range(D - 1)]
        # )

        if self.m == 'PPM':
            self.attenuation_U_layer = nn.ModuleList(
                [UNet(input_pts_dim, W)] + 
                [nn.Linear(W, W)]
        )
            self.signal_U_layer = nn.ModuleList(
                [UNet(input_view_dim + input_tx_dim + W, W//2)] +
                [nn.Linear(W//2, W//2)]
        )
            self.attenuation_U_layer1d = nn.ModuleList(
                [UNet1D(input_pts_dim, W)] + 
                [nn.Linear(W, W)]
        )
            self.signal_U_layer1d = nn.ModuleList(
                [UNet1D(input_view_dim + input_tx_dim + W, W//2)] +
                [nn.Linear(W//2, W//2)]
        )
            
        elif self.m == 'unet1':
            self.attenuation_U_1layer = nn.ModuleList(
                [SimpleUNet(input_pts_dim, W)] + 
                [nn.Linear(W, W)]
        )
            self.signal_U_1layer = nn.ModuleList(
                [SimpleUNet(input_view_dim + input_tx_dim + W, W//2)] +
                [nn.Linear(W//2, W//2)]
        )   
        elif self.m == 'unet3':
            self.attenuation_U_3layer = nn.ModuleList(
                [UNet3Layer(input_pts_dim, W)] + 
                [nn.Linear(W, W)]
        )
            self.signal_U_3layer = nn.ModuleList(
                [UNet3Layer(input_view_dim + input_tx_dim + W, W//2)] +
                [nn.Linear(W//2, W//2)]
        )
        
        elif self.m == 'unet2':
            self.attenuation_U_2layer = nn.ModuleList(
                [UNet2Down(input_pts_dim, W)] + 
                [nn.Linear(W, W)]
        )
            self.signal_U_2layer = nn.ModuleList(
                [UNet2Down(input_view_dim + input_tx_dim + W, W//2)] + 
                [nn.Linear(W//2, W//2)]
        )
        
        elif self.m == 'unet2f':
            self.attenuation_U_layer2 = nn.ModuleList(
                [UNet2(input_pts_dim, W)] + 
                [nn.Linear(W, W)]
        )
            self.signal_U_layer2 = nn.ModuleList(
                [UNet2(input_view_dim + input_tx_dim + W, W//2)] +
                [nn.Linear(W//2, W//2)]
        )
        elif self.m == 'powerMLP' or self.m == 'powerMLP3' or self.m == 'powerMLP4':
            self.attenuation_PW_layer = nn.ModuleList(
            [ResRePUBlock(input_pts_dim, W, repu_order=1.18)] +
            [ResRePUBlock(W, W, 1.18) if i not in skips else ResRePUBlock(W + input_pts_dim, W, 1.18)
             for i in range(D - 1)] +
            [nn.Linear(W, W)]
        )

            self.signal_PW_layer = nn.ModuleList(
            [ResRePUBlock(input_view_dim + input_tx_dim + W, W, 1.18)] +
            [ResRePUBlock(W, W//2, 1.18)] +
            [nn.Linear(W//2, W//2)]
        )
        elif self.m == 'powerMLP1':
            self.attenuation_PW_layer = nn.ModuleList(
            [nn.Sequential(ResRePUBlock(input_pts_dim, W, repu_order=1.18), nn.BatchNorm1d(W))] +
            [nn.Sequential(ResRePUBlock(W, W, 1.18), nn.BatchNorm1d(W)) if i not in skips else nn.Sequential(ResRePUBlock(W + input_pts_dim, W, 1.18), nn.BatchNorm1d(W))
             for i in range(D - 1)] +
            [nn.Linear(W, W)]
        )

            self.signal_PW_layer = nn.ModuleList(
            [nn.Sequential(ResRePUBlock(input_view_dim + input_tx_dim + W, W, 1.18), nn.BatchNorm1d(W))] +
            [nn.Sequential(ResRePUBlock(W, W//2, 1.18), nn.BatchNorm1d(W//2))] +
            [nn.Linear(W//2, W//2)]
        )

        elif self.m == 'powerMLP2':
            self.attenuation_PW_layer = nn.ModuleList(
            [nn.Sequential(ResRePUBlock(input_pts_dim, W, repu_order=1.18), nn.LayerNorm(W))] +
            [nn.Sequential(ResRePUBlock(W, W, 1.18), nn.LayerNorm(W)) if i not in skips else nn.Sequential(ResRePUBlock(W + input_pts_dim, W, 1.18), nn.LayerNorm(W))
             for i in range(D - 1)] +
            [nn.Linear(W, W)]
        )

            self.signal_PW_layer = nn.ModuleList(
            [nn.Sequential(ResRePUBlock(input_view_dim + input_tx_dim + W, W, 1.18), nn.LayerNorm(W))] +
            [nn.Sequential(ResRePUBlock(W, W//2, 1.18), nn.LayerNorm(W//2))] +
            [nn.Linear(W//2, W//2)]
        )
        elif self.m == 'pga' or self.m == 'pgap':
            if pga_backbone == 'mlp':
                # RFID-specific backbone: plain Linear + LayerNorm + LeakyReLU
                # blocks instead of ResRePU. ReLU-family activations have a
                # bounded, non-singular backward, eliminating the NaN-gradient
                # instability that RePU's power-law derivative triggers once
                # RFID (chunks=1) activations converge toward the near-zero
                # region (~iter 7k). Skip-connections are provided by the
                # forward loop's torch.cat([pts, x]) at `skips`, giving a
                # D-layer (here D=8) residual MLP.
                def _mlp_block(i, o):
                    return nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o),
                                         nn.LeakyReLU(0.01))
                self.attenuation_PW_layer = nn.ModuleList(
                [_mlp_block(input_pts_dim, W)] +
                [_mlp_block(W, W) if i not in skips else _mlp_block(W + input_pts_dim, W)
                 for i in range(D - 1)] +
                [nn.Linear(W, W)]
            )
                nn.init.xavier_uniform_(self.attenuation_PW_layer[-1].weight)
                nn.init.zeros_(self.attenuation_PW_layer[-1].bias)
                self.signal_PW_layer = nn.ModuleList(
                [_mlp_block(W, W)] +
                [_mlp_block(W, W//2)] +
                [nn.Linear(W//2, W//2)]
            )
            else:
                # Original ResRePU order restored to 1.18: the NaN instability
                # was NOT the RePU power — it was GWRFRayTracing's softmax
                # denominator (self.scale*self.temperature) collapsing to 0 via
                # weight_decay, now floored in that module. So the paper's
                # ResRePUBlock(1.18) backbone is safe to use again.
                _repu = 1.18
                self.attenuation_PW_layer = nn.ModuleList(
                [nn.Sequential(ResRePUBlock(input_pts_dim, W, repu_order=_repu), nn.LayerNorm(W))] +
                [nn.Sequential(ResRePUBlock(W, W, _repu), nn.LayerNorm(W)) if i not in skips else nn.Sequential(ResRePUBlock(W + input_pts_dim, W, _repu), nn.LayerNorm(W))
                 for i in range(D - 1)] +
                [nn.Linear(W, W)]
            )
                nn.init.xavier_uniform_(self.attenuation_PW_layer[-1].weight)
                nn.init.zeros_(self.attenuation_PW_layer[-1].bias)
                self.signal_PW_layer = nn.ModuleList(
                [nn.Sequential(ResRePUBlock(W, W, _repu), nn.LayerNorm(W))] +
                [nn.Sequential(ResRePUBlock(W, W//2, _repu), nn.LayerNorm(W//2))] +
                [nn.Linear(W//2, W//2)]
            )
            # nn.init.xavier_uniform_(self.signal_PW_layer[-1].weight)
            # nn.init.zeros_(self.signal_PW_layer[-1].bias)
            # self.signal_feature_layer = nn.Linear(W, W // 2)
            # self.fusion_layer = nn.Sequential(
            #     nn.Linear(W + W // 2, W),
            #     TanhSoftplus(alpha=0.05, beta=0.6, gamma=1.0),
            #     nn.Linear(W, 256),
            #     TanhSoftplus(alpha=0.05, beta=0.6, gamma=1.0),
            #     nn.Linear(256, 128),
            #     TanhSoftplus(alpha=0.05, beta=0.6, gamma=1.0),
            #     nn.Linear(128, 64)
            # )
            # self.signal_feature_layer = nn.Linear(W, W // 2)
            # self.fusion_layer = nn.Sequential(
            #     nn.Linear(W + W // 2, W),
            #     TanhSoftplus(alpha=0.05, beta=0.6, gamma=1.0),
            #     nn.Linear(W, 256),
            #     TanhSoftplus(alpha=0.05, beta=0.6, gamma=1.0),
            #     nn.Linear(256, 128),
            #     TanhSoftplus(alpha=0.05, beta=0.6, gamma=1.0),
            #     nn.Linear(128, 64)
            # )




        


        ## signal network
        # self.signal_linears = nn.ModuleList(
        #     [nn.Linear(input_view_dim + input_tx_dim + W, W)] +
        #     [nn.Linear(W, W//2)]
        # )
        if self.m != 'powerMLP4' and 'unet' not in self.m and self.m != 'pga' and self.m != 'pgap':
            self.attenuation_output = nn.Linear(W+input_dims['pts'], attn_output_dims * self.dim_per_num)
            self.feature_layer = nn.Linear(W+input_dims['pts'], W)
            self.signal_output = nn.Linear(W//2 + input_dims['pts'] + input_dims['view'] + input_dims['tx'], sig_output_dims * self.dim_per_num)
        elif 'unet' in self.m:
            self.attenuation_output = nn.Linear(W, attn_output_dims)
            self.feature_layer = nn.Linear(W, W)
            self.signal_output = nn.Linear(W//2, sig_output_dims)
        elif self.m == 'pga' or self.m == 'pgap':
            # self.attenuation_cross_attn = CrossAttention(
            #     dim=attn_output_dims * self.dim_per_num,
            #     heads=4
            # )
            self.attenuation_output = nn.Linear(W, attn_output_dims * self.dim_per_num)
            # nn.init.xavier_uniform_(self.attenuation_output.weight)
            # nn.init.zeros_(self.attenuation_output.bias)
            self.feature_layer = nn.Linear(W, W)
            # nn.init.xavier_uniform_(self.feature_layer.weight)
            # nn.init.zeros_(self.feature_layer.bias)
            # self.feature_fusion_layer = nn.Linear(W + input_view_dim + input_tx_dim, input_pts_dim)
            self.signal_output = nn.Linear(W//2, sig_output_dims * self.dim_per_num)
            # nn.init.xavier_uniform_(self.signal_output.weight) 
            # nn.init.zeros_(self.signal_output.bias)
            # self.sig_fusion_attn = SelfAttention(
            #     dim=input_view_dim + input_tx_dim + W,
            #     heads=1,
            #     causal=False
            # )
            # self.fusion_attn = Performer(dim=input_view_dim + input_tx_dim + W, depth=1, heads=1, causal=False, 
            #                              dim_head= input_view_dim + input_tx_dim + W)
            self.fusion_film = FiLMLayer(cond_dim=input_view_dim + input_tx_dim, feat_dim=W)
        else:
            self.attenuation_output = nn.Linear(W, attn_output_dims * self.dim_per_num)
            self.feature_layer = nn.Linear(W, W)
            self.signal_output = nn.Linear(W //2, sig_output_dims * self.dim_per_num)

        if self.m != 'powerMLP3' and 'unet' not in self.m and self.m != 'pga' and self.m != 'pgap':
            self.att_attention = Performer(dim=W, depth=1, heads=2, causal=False, dim_head= W // 2)
            self.sig_attention = Performer(dim=W // 2, depth=1, heads=2, causal=False, dim_head= W // 4)
        if self.m == 'pga':
            self.ray_tracing = GWRFRayTracing(D=attn_output_dims*self.dim_per_num+sig_output_dims*self.dim_per_num, 
                                              heads=10, hidden_dim=W, n_samples=n_samples, chunks=chunks, output_dim=output_dim)
        elif self.m == 'pgap':
            self.ray_tracing = GWRFOriRayTracing(D=attn_output_dims*self.dim_per_num+sig_output_dims*self.dim_per_num, 
                                              heads=10, hidden_dim=W, n_samples=n_samples, chunks=chunks, output_dim=output_dim)

        # Add weight initialization to ensure it does not output a constant
        self._init_weights()

    def _init_weights(self):
        """Initialize weights to ensure it does not output a constant"""
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                # Use Kaiming initialization to ensure the weights have enough variance
                # nn.init.xavier_uniform_(module.weight, gain=1.0)
                nn.init.xavier_normal_(module.weight, gain=1.12)
                if module.bias is not None:
                    # Use a small non-zero bias to avoid constant outputs
                    nn.init.uniform_(module.bias, -0.1, 0.1)
            elif isinstance(module, nn.Conv2d) or isinstance(module, nn.Conv1d):
                # Convolution layer initialization
                nn.init.xavier_uniform_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.uniform_(module.bias, -0.1, 0.1)
            elif isinstance(module, nn.LayerNorm):
                # LayerNorm initialization
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Dropout):
                # Ensure Dropout works during training
                module.train()

        # Special handling for the output layer, using Xavier initialization
        if hasattr(self, 'signal_output'):
            nn.init.xavier_uniform_(self.signal_output.weight, gain=0.5)
            if self.signal_output.bias is not None:
                nn.init.uniform_(self.signal_output.bias, -0.5, 0.5)

        # Special handling for the attention layer to ensure enough expressive power
        if hasattr(self, 'attenuation_output'):
            nn.init.xavier_uniform_(self.attenuation_output.weight, gain=0.5)
            if self.attenuation_output.bias is not None:
                nn.init.uniform_(self.attenuation_output.bias, -0.2, 0.2)

    def forward(self, pts, view, tx, is_embeded=[True, True, True]):
        """forward function of the model

        Parameters
        ----------
        pts: [batchsize, n_samples, 3], position of voxels
        view: [batchsize, n_samples, 3], view direction
        tx: [batchsize, n_samples, 3], position of transmitter

        Returns
        ----------
        outputs: [batchsize, n_samples, 4].   attn_amp, attn_phase, signal_amp, signal_phase
        """

        # position encoding
        if len(pts.shape) == 2:
            pts, view, tx = pts.unsqueeze(0), view.unsqueeze(0), tx.unsqueeze(0)
        # 3D inputs (e.g. RFID per-ray batches: [B, n_samples, 3]) → add chunks=1 axis
        # so the pga branch's 4D-unpack and GWRFRayTracing chunk view work uniformly.
        if len(pts.shape) == 3:
            pts, view, tx = pts.unsqueeze(1), view.unsqueeze(1), tx.unsqueeze(1)
        tx_o, pts_o, view_o = tx, pts, view
        B, C, P, _ = pts.shape     
        if self.m == 'pga' or self.m == 'pgap':
            pts_o, view_o, tx_o = pts, view, tx
            pts_e = self.embed_pts_fn(pts).contiguous()
            view_e = self.embed_view_fn(view).contiguous()
            tx_e = self.embed_tx_fn(tx).contiguous()

            if tx.shape[-1] < 10:
                cls = self.cls_encoder(pts, view, tx)
            else:
                cls = self.cls_encoder(pts, view, tx=None)
            # pts = torch.cat([cls, pts_e.view(B, C*P, -1)], dim=-2)
            # view = torch.cat([cls, view_e.view(B, C*P, -1)], dim=-2)
            # tx = torch.cat([cls, tx_e.view(B, C*P, -1)], dim=-2)
            pts = self.cls_with_pos_embedding(cls, pts_e.view(B, C*P, -1))
            view = self.cls_with_pos_embedding(cls, view_e.view(B, C*P, -1))
            # For CSI the uplink token width differs from the CLS width; project
            # the CLS token to the uplink width before prepending it.
            cls_tx = self.cls_tx_proj(cls) if hasattr(self, 'cls_tx_proj') else cls
            tx = self.cls_with_pos_embedding(cls_tx, tx_e.view(B, C*P, -1))

            # pts = self.pts_cls_attn(pts)
            # view = self.view_cls_attn(view)
            # tx = self.tx_cls_attn(tx)

            # Non-fatal sanitization: a transient NaN from the GATr/CLS path
            # (chunks=1 RFID batches are numerically touchier than BLE/MIMO's
            # chunks=36) must not hard-crash a 4-GPU DDP run. The training loop's
            # finite-gradient gate is the real defense; this just keeps forward
            # alive so that gate can skip the offending step.
            pts = torch.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0)
            view = torch.nan_to_num(view, nan=0.0, posinf=0.0, neginf=0.0)
            tx = torch.nan_to_num(tx, nan=0.0, posinf=0.0, neginf=0.0)
            # pts = self.embed_pts_fn(pts)
            # emb_input = self.embed_fn(emb_input)

            # x = self.tokenizer(tx, pts, view, scalar=[False, False, False], is_embeded=is_embeded)
            # tx, pts, view = x['tx'], x['ro'], x['rd']
            # pts = self.embed_pts_fn(pts)
            # view = self.embed_view_fn(view)
            # if tx.shape[-1] > 10:
            #     tx = self.embed_tx_fn(tx)
            # else:
            #     tx = self.embed_pts_fn(tx)
            # embed_output = self.embed_fn(view, pts, tx)
            # tx, pts, view = embed_output['channel_enc'], embed_output['position_enc'], embed_output['direction_enc']
        else:
            pts = self.embed_pts_fn(pts)
            view = self.embed_view_fn(view)
            tx = self.embed_tx_fn(tx)
        
            assert torch.isnan(pts).any() == False, "pts is nan"
            assert torch.isnan(view).any() == False, "view is nan"
            assert torch.isnan(tx).any() == False, "tx is nan"

        shape = pts.shape

        # if Linear
        if self.m == 'KANLinear' or self.m == 'Linear' or self.m == 'powerMLP' or self.m == 'powerMLP1' or self.m == 'powerMLP2' or self.m == 'powerMLP3' or self.m == 'powerMLP4':
            view = view.view(-1, list(view.shape)[-1])
            tx = tx.view(-1, list(tx.shape)[-1])


        x = pts
        
        # # if Unet
        if len(x.shape) != 3 and self.m == 'PPM':
            if len(x.shape) != 3:
                x = pts.permute(0, 3, 1, 2)
        
                for i, layer in enumerate(self.attenuation_U_layer):
                    if i == 0:
                        x = layer(x)
                    else:
                        x = F.leaky_relu(layer(x))
            
        elif len(x.shape) == 3 and self.m == 'PPM':
            x = pts.permute(0, 2, 1)
    
            for i, layer in enumerate(self.attenuation_U_layer1d):
                if i == 0:
                    x = layer(x)
                else:
                    x = F.leaky_relu(layer(x))

        elif self.m == 'unet3':
            x = pts.permute(0, 3, 1, 2)
        
            for i, layer in enumerate(self.attenuation_U_3layer):
                if i == 0:
                    x = layer(x)
                else:
                    x = F.leaky_relu(layer(x))

        elif self.m == 'unet1':
            x = pts.permute(0, 3, 1, 2)
        
            for i, layer in enumerate(self.attenuation_U_1layer):
                if i == 0:
                    x = layer(x)
                else:
                    x = F.leaky_relu(layer(x))
            
        elif self.m == 'unet2':
            x = pts.permute(0, 3, 1, 2)
        
            for i, layer in enumerate(self.attenuation_U_2layer):
                if i == 0:
                    x = layer(x)
                else:
                    x = F.leaky_relu(layer(x))

        elif self.m == 'unet2f':
            x = pts.permute(0, 3, 1, 2)
        
            for i, layer in enumerate(self.attenuation_U_layer2):
                if i == 0:
                    x = layer(x)
                else:
                    x = F.leaky_relu(layer(x))
        elif self.m == 'KANLinear':
            for i, layer in enumerate(self.attenuation_K_layer):
                x = F.relu(layer(x))
                if i in self.skips:
                    x = torch.cat([pts, x], -1)
        elif self.m == 'powerMLP' or self.m == 'powerMLP1' or self.m == 'powerMLP2' or self.m == 'powerMLP3' or self.m == 'powerMLP4':
            for i, layer in enumerate(self.attenuation_PW_layer):
                x = layer(x)
                if i in self.skips:
                    x = torch.cat([pts, x], -1)
        elif self.m == 'pga' or self.m == 'pgap':
            for i, layer in enumerate(self.attenuation_PW_layer):
                # print(f"Debug - layer {i} mean: {x.mean():.6f}, layer {i} std: {x.std():.6f}, layer {i} min: {x.min():.6f}, layer {i} max: {x.max():.6f}")
                x = layer(x)
                if i in self.skips:
                    x = torch.cat([pts, x], -1)
            

        # if Transformer_VAE
        # x = pts
        # for i, layer in enumerate(self.attenuation_T_layer):
        #     if i == 0:
        #         x, a_mu, a_std = layer(x)
        #         x = F.leaky_relu(x[0])
        #     else:
        #         x = F.leaky_relu(layer(x))


        # if Linear
        # for i, layer in enumerate(self.attenuation_linears):
        #     x = F.leaky_relu(layer(x))
        #     if i in self.skips:
        #         x = torch.cat([pts, x], -1)


        mid_shape = x.shape
        x_mid = x.view(shape[0], -1, mid_shape[-1])
        pts_mid = pts_o.view(shape[0], -1, pts_o.shape[-1])
        # mask = self.att_attention.generate_square_subsequent_mask(x_mid.size(0))
        if self.m != 'powerMLP3' and 'unet' not in self.m and self.m != 'pga' and self.m != 'pgap':
            x_mid = self.att_attention(x_mid) # , x_mid, src_mask=mask, tgt_mask=mask


        if self.m != 'powerMLP4' and 'unet' not in self.m and self.m != 'pga' and self.m != 'pgap':
            x = torch.concat([x_mid, pts_mid], dim=-1)
        else:
            x = x_mid

        attn = self.attenuation_output(x) 
        # attn = x
        # pts_global = self.attn_proj_global(pts_global).unsqueeze(1)
        # attn = self.attenuation_cross_attn(attn, context=pts_global)
        feature = self.feature_layer(x)
        if 'unet' in self.m or self.m == 'pga' or self.m == 'pgap':
            feature = feature.view(*shape[:-1], -1)
        else:
            feature = feature.view(-1, feature.shape[-1])
        
        if self.m == 'pga' or self.m == 'pgap':
            # x = torch.cat([feature, view, tx], -1).reshape(shape[0], shape[1], -1)
            # x = self.fusion_attn(x)
            if self.training and torch.rand(1).item() < 0.01:  # print debug info with 1% probability
                print(f"Debug - feature mean: {feature.mean():.6f}, feature std: {feature.std():.6f}, feature min: {feature.min():.6f}, feature max: {feature.max():.6f}")
                print(f"Debug - view mean: {view.mean():.6f}, view std: {view.std():.6f}, view min: {view.min():.6f}, view max: {view.max():.6f}")
                print(f"Debug - tx mean: {tx.mean():.6f}, tx std: {tx.std():.6f}, tx min: {tx.min():.6f}, tx max: {tx.max():.6f}")
            x = self.fusion_film(feature, torch.cat([view, tx], -1))
            if self.training and torch.rand(1).item() < 0.01:  # print debug info with 1% probability
                print(f"Debug - x mean: {x.mean():.6f}, x std: {x.std():.6f}, x min: {x.min():.6f}, x max: {x.max():.6f}")
            if self.training and torch.rand(1).item() < 0.01:  # print debug info with 1% probability
                print(f"Debug - x mean: {x.mean():.6f}, x std: {x.std():.6f}, x min: {x.min():.6f}, x max: {x.max():.6f}")
            # x = self.sig_fusion_attn(x)
        else:
            x = torch.cat([feature, view, tx], -1)


        # if Unet
        if len(x.shape) != 3 and self.m == 'PPM':
            if len(x.shape) != 3:
                x = x.permute(0, 3, 1, 2)
        
                for i, layer in enumerate(self.signal_U_layer):
                    if i == 0:
                        x = layer(x)
                    else:
                        x = F.leaky_relu(layer(x))
            
        elif len(x.shape) == 3 and self.m == 'PPM':
            x = x.permute(0, 2, 1)
    
            for i, layer in enumerate(self.signal_U_layer1d):
                if i == 0:
                    x = layer(x)
                else:
                    x = F.leaky_relu(layer(x))

        elif self.m == 'unet3':
            x = x.permute(0, 3, 1, 2)
        
            for i, layer in enumerate(self.signal_U_3layer):
                if i == 0:
                    x = layer(x)
                else:
                    x = F.leaky_relu(layer(x))

        elif self.m == 'unet1':
            x = x.permute(0, 3, 1, 2)
        
            for i, layer in enumerate(self.signal_U_1layer):
                if i == 0:
                    x = layer(x)
                else:
                    x = F.leaky_relu(layer(x))
            
        elif self.m == 'unet2':
            x = x.permute(0, 3, 1, 2)
        
            for i, layer in enumerate(self.signal_U_2layer):
                if i == 0:
                    x = layer(x)
                else:
                    x = F.leaky_relu(layer(x))

        elif self.m == 'unet2f':
            x = x.permute(0, 3, 1, 2)
        
            for i, layer in enumerate(self.signal_U_layer2):
                if i == 0:
                    x = layer(x)
                else:
                    x = F.leaky_relu(layer(x))

        elif self.m == 'KANLinear':
            for i, layer in enumerate(self.signal_K_layer):
                x = F.relu(layer(x))
        
        elif self.m == 'powerMLP' or self.m == 'powerMLP1' or self.m == 'powerMLP2' or self.m == 'powerMLP3' or self.m == 'powerMLP4':
            for i, layer in enumerate(self.signal_PW_layer):
                x = layer(x)
        elif self.m == 'pga' or self.m == 'pgap':
            for i, layer in enumerate(self.signal_PW_layer):
                x = layer(x)
                

        

        # if Linear
        # for i, layer in enumerate(self.signal_linears):
        #     x = F.leaky_relu(layer(x))

        # if Transformer_VAE
        # for i, layer in enumerate(self.signal_T_layer):
        #     if i == 0:
        #         x, s_mu, s_std = layer(x)
        #         x = F.leaky_relu(x[0])
        #     else:
        #         x = F.leaky_relu(layer(x))

        x_mid = x.view(shape[0], -1, x.shape[-1])
        # sig_mask = self.att_attention.generate_square_subsequent_mask(x_mid.size(0))
        if self.m != 'powerMLP3' and 'unet' not in self.m and self.m != 'pga' and self.m != 'pgap':
            x_mid = self.sig_attention(x_mid) # , x_mid, src_mask=sig_mask, tgt_mask=sig_mask
        # x_mid = self.sig_encoder(x_mid)
        tx_mid = tx_o.view(shape[0], -1, tx_o.shape[-1])
        view_mid = view_o.contiguous().view(shape[0], -1, view_o.shape[-1])
        if self.m != 'powerMLP4' and 'unet' not in self.m and self.m != 'pga' and self.m != 'pgap':
            x = torch.concat([x_mid, pts_mid, tx_mid, view_mid], dim=-1)
        else:
            x = x_mid

        signal = self.signal_output(x)    #[batchsize, n_samples, 2]
        # signal = x
        
        # Add an output check to prevent the model from outputting a constant
        if not self.training:  # check during testing
            signal_std = torch.std(signal)
            signal_mean = torch.mean(signal)
            if signal_std < 1e-6:  # if the std is too small, the output is nearly constant
                print(f"Warning: Signal output is nearly constant! Mean: {signal_mean:.6f}, Std: {signal_std:.6f}")
                # Add small random noise to break the constant output
                noise = torch.randn_like(signal) * 0.01
                signal = signal + noise
        
        # if tx_o.shape[-1] < 10:
        #     emb_global = self.sig_tx_proj_global(view_global).unsqueeze(1)
        # else:
        #     emb_global = self.sig_view_proj_global(torch.cat([view_global, tx_global], -1)).unsqueeze(1)
        # signal = self.signal_cross_attn(signal, context=emb_global)
        # if self.m == 'pga' or self.m == 'pgap':
        #     signal_feature = self.signal_feature_layer(x).view(feature.shape[:-1] + (-1,))
        #     fusion_feature = torch.cat([feature, signal_feature], dim=-1)
        #     if fusion_feature.shape[-1] == 3:
        #         fusion_feature = fusion_feature.mean(dim=-2)
        #     else:
        #         fusion_feature = fusion_feature.mean(dim=(-2, -3))

        #     pinn_in = fusion_feature

        #     pinn_out = self.fusion_layer(fusion_feature)
        if self.m != 'pga' and self.m != 'pgap':
            attn_shape, signal_shape = attn.shape, signal.shape
            attn, signal = attn.view(*attn_shape[:-1], -1, self.dim_per_num), signal.view(*signal_shape[:-1], -1, self.dim_per_num)
            attn, signal = attn.mean(dim=-1), signal.mean(dim=-1)
            outputs = torch.cat([attn, signal], -1).contiguous()  # [batchsize, n_samples, 4]  
        else:
            outputs = torch.cat([attn, signal], -1).contiguous()

        if 'unet' in self.m:
            outputs = outputs.view(shape[:-1]+outputs.shape[-1:]) 
        # else:
        #     # Improve the output aggregation: avoid over-averaging
        #     outputs = outputs.view(*shape[:-1], -1, self.dim_per_num)
        #     outputs = outputs.mean(dim=-1)
            

        if self.m == 'pga' or self.m == 'pgap':
            outputs = self.ray_tracing(outputs)

        # Add debug info to monitor output changes
        if self.training and torch.rand(1).item() < 0.01:  # print debug info with 1% probability
            print(f"Debug - pts shape: {pts.shape}, pts std: {pts.std():.6f}")
            print(f"Debug - view shape: {view.shape}, view std: {view.std():.6f}")
            print(f"Debug - tx shape: {tx.shape}, tx std: {tx.std():.6f}")
            print(f"Debug - attn shape: {attn.shape}, attn std: {attn.std():.6f}")
            print(f"Debug - signal shape: {signal.shape}, signal std: {signal.std():.6f}")
            print(f"Debug - feature min: {feature.min():.6f}, feature max: {feature.max():.6f}")
            print(f"Debug - outputs shape: {outputs.shape}, outputs std: {outputs.std():.6f}")
            print(f"Debug - outputs min: {outputs.min():.6f}, outputs max: {outputs.max():.6f}")
            
            
            print("---")

        # if U_net / Linear
        return outputs, None, None
        
        # if Transformer_VAE
        # return outputs.view(shape[:-1]+outputs.shape[-1:]), [a_mu, a_std], [s_mu, s_std]


class VAE(nn.Module):
    def __init__(self, N_a, N_b, latent_dim=50, beta=0.1):
        """
        Parameters:
          - N_a, N_b: define the spatial dimensions of the channel matrix; input matrix size is 2×N_a×N_b
          - latent_dim: latent variable dimension (fixed to 50 here)
          - beta: weighting hyperparameter for the KL loss
        """
        super(VAE, self).__init__()
        
        self.N_a = N_a
        self.N_b = N_b
        # dimension of the flattened input data: 2 × N_a × N_b, 3 in rfid
        self.input_dim = 2 * N_a * N_b
        self.latent_dim = latent_dim
        self.beta = beta

        # Encoder network: 3 fully connected layers
        # first layer: input -> 64
        self.enc_fc1 = nn.Linear(self.input_dim, 64)
        # second layer: 64 -> 64
        self.enc_fc2 = nn.Linear(64, 64)
        # third layer: 64 -> 100 (later split into μ (50) and logvar (50))
        self.enc_fc3 = nn.Linear(64, latent_dim * 2)

        # Decoder network: 4 fully connected layers
        # first layer: latent_dim -> 50
        self.dec_fc1 = nn.Linear(latent_dim, latent_dim)
        # second layer: 50 -> 64
        self.dec_fc2 = nn.Linear(latent_dim, 64)
        # third layer: 64 -> 64
        self.dec_fc3 = nn.Linear(64, 64)
        # fourth layer: 64 -> 2×N_a×N_b
        # self.dec_fc4 = nn.Linear(64,self.input_dim)
        self.dec_fc4 = nn.Linear(64, 1)


        # self.out = nn.Linear(self.input_dim, 1)
        
        # activation functions
        self.leaky_relu = nn.LeakyReLU(inplace=True)
        self.tanh = nn.Tanh()

    def encode(self, x):
        """
        Encoder part:
          - input x: size (batch_size, 2, N_a, N_b)
          - Flatten to (batch_size, 2×N_a×N_b)
          - three fully connected layers; the first two use LeakyReLU, the third has no activation
          - split the third layer's output evenly into μ and logvar, each vector of size latent_dim (=50)
        """
        batch_size = x.size(0)
        # flatten the input
        x = x.view(batch_size, -1)  # (batch_size, 2*N_a*N_b)
        h1 = self.leaky_relu(self.enc_fc1(x))
        h2 = self.leaky_relu(self.enc_fc2(h1))
        h3 = self.enc_fc3(h2)  # output size (batch_size, 100)
        mu = h3[:, :self.latent_dim]      # first 50 dims as the mean
        logvar = h3[:, self.latent_dim:]    # last 50 dims as the log variance
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """
        Use the reparameterization trick to sample the latent variable z = μ + ε * exp(0.5 * logvar)
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        """
        Decoder part:
          - input z: sampled latent variable, size (batch_size, latent_dim)
          - through four fully connected layers; the first three use LeakyReLU activation, the last uses Tanh
          - reshape the output vector to (batch_size, 2, N_a, N_b)
        """
        h1 = self.leaky_relu(self.dec_fc1(z))
        h2 = self.leaky_relu(self.dec_fc2(h1))
        h3 = self.leaky_relu(self.dec_fc3(h2))
        h4 = self.tanh(self.dec_fc4(h3))  # output size (batch_size, 2*N_a*N_b)
        # batch_size = h4.size(0)
        x_recon = h4
        return x_recon

    def forward(self, x):
        """
        Forward pass:
          - the encoder produces μ and logvar
          - use reparameterize to sample the latent variable z
          - the decoder reconstructs the downlink channel matrix from z
          - compute the reconstruction loss (MSE) and the KL divergence
          - total loss = reconstruction loss + beta * KL divergence
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_pred = self.decode(z)
        # x_pred = self.decode(z).view(-1, self.input_dim)
        # out = self.out(x_pred)
        # compute the reconstruction loss (sum is used as the reduction here; choose mean if needed)
        # compute the KL divergence (per the formula: 0.5 * sum( μ^2 + exp(logvar) - logvar - 1 ))
        kl_loss = 0.5 * torch.sum(mu.pow(2) + torch.exp(logvar) - logvar - 1)
        # total loss (the optimization objective is to minimize this loss)
        return x_pred, kl_loss


class UNet2Down(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base_channels=64):
        super(UNet2Down, self).__init__()
        
        # Encoder part
        self.inc = DoubleConv(in_channels, base_channels)  # initial conv layer without downsampling

        self.down1 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(base_channels, base_channels * 2)
        )

        self.down2 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(base_channels * 2, base_channels * 4)  # Bottleneck region
        )

        # Decoder part
        self.up1 = nn.ConvTranspose2d(base_channels*4, base_channels*2, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(base_channels*4, base_channels*2)  # skip corresponding to down1

        self.up2 = nn.ConvTranspose2d(base_channels*2, base_channels, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(base_channels*2, base_channels)    # skip corresponding to inc
        
        self.outc = nn.Conv2d(base_channels, out_channels, kernel_size=1)
        
    def forward(self, x):
        # Encoder
        x1 = self.inc(x)    # [B, base, H, W]
        x2 = self.down1(x1) # [B, base*2, H/2, W/2]
        x3 = self.down2(x2) # [B, base*4, H/4, W/4]

        # Decoder
        x = self.up1(x3) # [B, base*2, H/2, W/2]
        # concatenate the skip connection
        x = torch.cat([x2, x], dim=1)
        x = self.conv1(x)
        
        x = self.up2(x) # [B, base, H, W]
        x = torch.cat([x1, x], dim=1)
        x = self.conv2(x)

        logits = self.outc(x) # [B, out_channels, H, W]
        return logits.permute(0, 2, 3, 1) 

class UNet3Layer(nn.Module):
    def __init__(self, in_channels, out_channels, base_channels=64, pool_size=[1,2]):
        super(UNet3Layer, self).__init__()
        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = DoubleConv(base_channels, 2*base_channels)
        self.down2 = DoubleConv(2*base_channels, 4*base_channels)
        self.down3 = DoubleConv(4*base_channels, 8*base_channels)
        
        self.up1 = nn.ConvTranspose2d(8*base_channels, 4*base_channels, kernel_size=2, stride=2)
        self.upconv1 = DoubleConv(8*base_channels, 4*base_channels)
        
        self.up2 = nn.ConvTranspose2d(4*base_channels, 2*base_channels, kernel_size=2, stride=2)
        self.upconv2 = DoubleConv(4*base_channels, 2*base_channels)
        
        self.up3 = nn.ConvTranspose2d(2*base_channels, base_channels, kernel_size=2, stride=2)
        self.upconv3 = DoubleConv(2*base_channels, base_channels)

        self.outc = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def adaptive_pooling(self, x):
        _, _, h, w = x.size()
        pad_h = h % 2
        pad_w = w % 2
        if pad_h != 0 or pad_w != 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')
        return F.max_pool2d(x, kernel_size=2, stride=2)
    
    def crop_to_match(self, x1, x2):
        if x1.size(2) > x2.size(2):
            x1 = x1[:, :, :x2.size(2)]
        elif x2.size(2) > x1.size(2):
            x2 = x2[:, :, :x1.size(2)]
        return x1, x2
    



    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.adaptive_pooling(x1)
        x2 = self.down1(x2)
        x3 = self.adaptive_pooling(x2)
        x3 = self.down2(x3)
        x4 = self.adaptive_pooling(x3)
        x4 = self.down3(x4)


        x = self.up1(x4)

        x, x3 = self.crop_to_match(x, x3)
        x = torch.cat([x, x3], dim=1)
        x = self.upconv1(x)

        x = self.up2(x3)

        x, x2 = self.crop_to_match(x, x2)
        x = torch.cat([x, x2], dim=1)
        x = self.upconv2(x)

        x = self.up3(x)

        x, x1 = self.crop_to_match(x, x1)
        x = torch.cat([x, x1], dim=1)
        x = self.upconv3(x)

        x = self.outc(x)
        return x.permute(0, 2, 3, 1) 

class SimpleUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base_channels=64):
        super(SimpleUNet, self).__init__()
        
        # Encoder part
        self.inc = DoubleConv(in_channels, base_channels)  # initial conv layer without downsampling
        self.down1 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(base_channels, base_channels * 2)
        )

        # Decoder part
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(base_channels * 2, base_channels)  # skip corresponding to down1
        
        self.outc = nn.Conv2d(base_channels, out_channels, kernel_size=1)
        
    def forward(self, x):
        # Encoder
        x1 = self.inc(x)     # [B, base, H, W]
        x2 = self.down1(x1)  # [B, base*2, H/2, W/2]

        # Decoder
        x = self.up1(x2)     # [B, base, H, W]
        # concatenate the skip connection
        x = torch.cat([x1, x], dim=1)
        x = self.conv1(x)

        logits = self.outc(x) # [B, out_channels, H, W]
        return logits.permute(0, 2, 3, 1)  # change output dimensions to fit certain downstream processing

class KANFiLMModulation(nn.Module):
    def __init__(self, global_dim, target_dim, hidden_dim=32):
        """
        global_dim: D_g (pts_global or view_global)
        target_dim: D_in (dim of input to be modulated)
        """
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(global_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 2 * target_dim)
        )

    def forward(self, pts_global, view_global, x, tx_global=None):
        """
        pts_global: [B, D_g]
        view_global: [B, D_g]
        x: [B, C*N, D_in]  -- input to be modulated
        """
        B, N, D_in = x.shape
        if tx_global is not None:
            cond = torch.cat([pts_global, view_global, tx_global], dim=-1)  # [B, 2*D_g]
        else:
            cond = torch.cat([pts_global, view_global], dim=-1)  # [B, 2*D_g]
        gamma_beta = self.mlp(cond)  # [B, 2*D_in]
        gamma, beta = gamma_beta[:, :D_in], gamma_beta[:, D_in:]  # each is [B, D_in]

        # expand to match x
        gamma = gamma.view(B, 1, D_in)
        beta = beta.view(B, 1, D_in)


        x_mod = gamma * x + beta
        return x_mod