import torch
import torch.nn as nn
import torch.nn.functional as F
import math


import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- Helper: global numerical stabilization ----
def num_stable(x, eps=1e-6):
    return torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6).clamp(-1e6, 1e6)

# ---- PGA Tokenizer ----
class IntegratedPGATokenizer(nn.Module):
    def __init__(self, normalize_output=True):
        super().__init__()
        self.normalize_output = normalize_output
        # blade indices roughly the same as your original definition...
        self.SCALAR_IDX = 0
        self.E123_IDX = 14; self.E023_IDX = 13
        self.E013_IDX = 12; self.E012_IDX = 11
        self.E01_IDX  = 5;  self.E02_IDX  = 6; self.E03_IDX = 7

    def encode_point(self, pos):
        # supports [B,D,3] or [B,D,S,3]
        orig_dim = pos.dim()
        if orig_dim == 3:
            pos = pos.unsqueeze(2); squeeze = True
        else:
            squeeze = False
        B,D,S,_ = pos.shape
        mv = pos.new_zeros(B, D, S, 16)

        if self.normalize_output:
            norm = pos.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            pos_n = pos / norm
            scale = torch.tanh(norm / 10.0)
        else:
            pos_n = pos; scale = pos.new_ones(pos.shape[:-1] + (1,))

        mv[..., self.E123_IDX] = 1.0
        mv[..., self.E023_IDX] = num_stable(pos_n[...,0] * scale[...,0])
        mv[..., self.E013_IDX] = num_stable(pos_n[...,1] * scale[...,0])
        mv[..., self.E012_IDX] = num_stable(pos_n[...,2] * scale[...,0])

        if squeeze:
            mv = mv.squeeze(2)
        return mv

    def encode_direction(self, dir):
        orig_dim = dir.dim()
        if orig_dim == 3:
            dir = dir.unsqueeze(2); squeeze = True
        else:
            squeeze = False
        B,D,S,_ = dir.shape
        mv = dir.new_zeros(B, D, S, 16)

        d = F.normalize(dir, p=2, dim=-1, eps=1e-6)
        mv[..., self.E01_IDX] = num_stable(d[...,0])
        mv[..., self.E02_IDX] = num_stable(d[...,1])
        mv[..., self.E03_IDX] = num_stable(d[...,2])

        if squeeze:
            mv = mv.squeeze(2)
        return mv

# ---- Direction Encoder ----
class StablePGAViewDirectionEncoder(nn.Module):
    def __init__(self, embed_dim=64, num_fourier_bands=4, max_freq=8.0):
        super().__init__()
        self.tokenizer = IntegratedPGATokenizer(normalize_output=True)
        self.freqs = nn.Parameter(
            torch.exp(torch.linspace(0, math.log(max_freq), num_fourier_bands)),
            requires_grad=False
        )
        fourier_dim = 3 * 2 * num_fourier_bands
        self.fourier_encoder = nn.Sequential(
            nn.Linear(fourier_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, embed_dim//2),
            nn.Tanh()
        )
        self.geom_encoder = nn.Sequential(
            nn.Linear(16, embed_dim//2),
            nn.LayerNorm(embed_dim//2),
            nn.GELU(),
            nn.Linear(embed_dim//2, embed_dim//2),
            nn.Tanh()
        )
        self.output_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.Tanh()
        )

    def forward(self, directions):
        # directions: [B, R, 3] or [B, C, R, 3]
        orig = directions.shape
        if directions.dim() == 4:
            B,C,R,_ = orig; directions = directions.view(B*C, R, 3)
        else:
            B,R,_ = orig; C=1

        pga = self.tokenizer.encode_direction(directions)  # [B*C,R,16]
        biv = pga[..., [5,6,7]]  # [B*C,R,3]

        # Fourier
        x = biv.unsqueeze(-1) * self.freqs  # [B*C,R,3,F]
        x = torch.cat([torch.sin(2*math.pi*x), torch.cos(2*math.pi*x)], dim=-1)
        x = x.view(B*C, R, -1)
        x = self.fourier_encoder(x)

        g = self.geom_encoder(pga)  # [B*C,R,embed//2]
        out = torch.cat([x, g], dim=-1)  # [B*C,R,embed]
        out = self.output_proj(out)
        out = num_stable(out)

        if C>1:
            out = out.view(B, C, R, -1)
        return out

# ---- Position Encoder ----
class StablePGASampledPointsEncoder(nn.Module):
    def __init__(self, embed_dim=64, num_layers=2, use_relative_encoding=True, max_points=256):
        super().__init__()
        self.tokenizer = IntegratedPGATokenizer(normalize_output=True)
        self.emb = embed_dim
        self.use_rel = use_relative_encoding
        # trivector only
        self.tri_enc = nn.Sequential(
            nn.Linear(4, embed_dim//2),
            nn.LayerNorm(embed_dim//2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim//2, embed_dim//2),
            nn.Tanh()
        )
        # full multivector
        self.full_enc = nn.Sequential(
            nn.Linear(16, embed_dim//2),
            nn.LayerNorm(embed_dim//2),
            nn.GELU(),
            nn.Linear(embed_dim//2, embed_dim//2),
            nn.Tanh()
        )
        if self.use_rel:
            self.rel_enc = nn.Sequential(
                nn.Linear(16, embed_dim//4),
                nn.LayerNorm(embed_dim//4),
                nn.GELU(),
                nn.Tanh()
            )
            self.max_pts = max_points
            self.rel_bias = nn.Parameter(
                torch.zeros(1, 1, max_points, max_points, embed_dim//4),
                requires_grad=True
            )
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, embed_dim*2),
                nn.LayerNorm(embed_dim*2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(embed_dim*2, embed_dim),
                nn.LayerNorm(embed_dim),
            ) for _ in range(num_layers)
        ])
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(self, pts):
        # pts: [B, R, P, 3] or [B, C, R, P, 3]
        orig = pts.shape
        if pts.dim()==5:
            B,C,R,P,_ = orig; pts = pts.view(B*C, R, P, 3)
        else:
            B,R,P,_ = orig; C=1

        pga = self.tokenizer.encode_point(pts)  # [B*C,R,P,16]
        tri = pga[..., [11,12,13,14]]           # [B*C,R,P,4]
        x1  = self.tri_enc(tri)
        x2  = self.full_enc(pga)
        x   = torch.cat([x1,x2], dim=-1)        # [B*C,R,P,emb]

        if self.use_rel and P<=self.max_pts:
            # compute pairwise difference
            a = pga.unsqueeze(-2)  # [B*C,R,1,P,16]
            b = pga.unsqueeze(-3)  # [B*C,R,P,1,16]
            rel= torch.tanh((a-b)/5.0)*5.0       # clamp
            rb = self.rel_bias[..., :P, :P, :]   # [1,1,P,P,emb//4]
            rel = self.rel_enc(rel) + rb
            # aggregate
            w   = F.softmax(rel.sum(-1)/math.sqrt(self.emb//4), dim=-1)
            agg = (w.unsqueeze(-1)*rel).sum(-2)  # [B*C,R,P,emb//4]
            x   = torch.cat([x, agg], dim=-1)
            x   = x[..., :self.emb]             # keep emb

        # residual layers
        for layer in self.layers:
            r = x
            x = layer(x) + r
            x = torch.tanh(x/2.0)*2.0

        out = self.out_norm(x)
        out = num_stable(out)
        if C>1:
            out = out.view(B, C, R, P, -1)
        return out

# ---- Channel Encoder ----
class StableChannelEncoder(nn.Module):
    def __init__(self, channel_dim=52, embed_dim=64, ga_dim=16, use_ga=False, heads=4):
        super().__init__()
        self.use_ga = use_ga
        if use_ga:
            self.ga_proj = nn.Sequential(
                nn.Linear(channel_dim, ga_dim*2),
                nn.LayerNorm(ga_dim*2),
                nn.GELU(),
                nn.Linear(ga_dim*2, ga_dim),
                nn.Tanh()
            )
            in_dim=ga_dim
        else:
            in_dim=channel_dim
        self.attn = nn.MultiheadAttention(embed_dim, heads, batch_first=True)
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, embed_dim*2),
            nn.LayerNorm(embed_dim*2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim*2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.Tanh()
        )
        self.relation = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.Tanh()
        )
    def forward(self, ch):
        # ch: [B,R,P,C]
        B,R,P,C = ch.shape
        x = F.layer_norm(ch, [C], eps=1e-6)
        if self.use_ga:
            x = self.ga_proj(x)
        f = self.encoder(x)  # [B,R,P,E]
        g = f.view(B*R, P, -1)
        a,_ = self.attn(g, g, g)
        a = a.view(B, R, P, -1)
        r = self.relation(a)
        out = f + 0.5*r
        out = F.layer_norm(out, [out.size(-1)], eps=1e-6)
        out = torch.tanh(out/2.0)*2.0
        return num_stable(out)

# ---- Integrated Fusion Module ----
class IntegratedPGAPositionEncoding(nn.Module):
    def __init__(self,
                 channel_dim=52,
                 d_emb=64, p_emb=64, c_emb=64,
                 fusion='attention', final_emb=256):
        super().__init__()
        self.fusion = fusion; self.final=final_emb
        self.dir_enc = StablePGAViewDirectionEncoder(embed_dim=d_emb)
        self.pos_enc = StablePGASampledPointsEncoder(embed_dim=p_emb)
        self.cha_enc = StableChannelEncoder(channel_dim, c_emb, use_ga=False)
        if fusion=='attention':
            self.dp = nn.Linear(d_emb, final_emb)
            self.pp = nn.Linear(p_emb, final_emb)
            self.cp = nn.Linear(c_emb, final_emb)
            self.attn = nn.MultiheadAttention(final_emb, 8, batch_first=True)
            self.fn   = nn.LayerNorm(final_emb)
        else:
            tot = d_emb+p_emb+c_emb
            self.fuse = nn.Sequential(
                nn.Linear(tot, final_emb*2),
                nn.LayerNorm(final_emb*2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(final_emb*2, final_emb),
                nn.LayerNorm(final_emb),
                nn.Tanh()
            )
    def forward(self, rd, pts, ch):
        # rd:[B,R,3], pts:[B,R,P,3], ch:[B,R,P,C]
        B,R,P,_ = pts.shape
        de = self.dir_enc(rd)           # [B,R,d_emb]
        pe = self.pos_enc(pts)          # [B,R,P,p_emb]
        ce = self.cha_enc(ch)           # [B,R,P,c_emb]

        if self.fusion=='attention':
            # expand de to [B,R,P,E]
            d2 = de.unsqueeze(2).expand(-1,-1,P,-1)
            f  = torch.stack([self.dp(d2), self.pp(pe), self.cp(ce)], dim=3)
            f  = f.view(B*R*P,3,self.final)
            q  = self.pp(pe).view(B*R*P,1,self.final)
            a,_= self.attn(q,f,f)
            out= a.view(B,R,P,self.final)
            out= self.fn(out)
        else:
            cat = torch.cat([de.unsqueeze(2).expand(-1,-1,P,-1),
                             pe, ce], dim=-1)
            out = self.fuse(cat)

        return num_stable(out)



# class NeighborhoodAwarePositionalEncoding(nn.Module):
#     """
#     Efficient positional encoding - removes time-consuming neighborhood search and complex MLP

#     Optimization strategy:
#     1. Use a fixed grid neighborhood instead of dynamic search
#     2. Simplify the number of Fourier encoding layers
#     3. Remove the complex attention mechanism
#     4. Use a simpler MLP structure
#     """
    
#     def __init__(self, 
#                  pos_dim=3,
#                  embed_dim=64,
#                  num_fourier_levels=3,  # reduce Fourier layers
#                  grid_size=3):          # use fixed 3x3 grid neighborhood
#         super().__init__()
        
#         self.pos_dim = pos_dim
#         self.embed_dim = embed_dim
#         self.num_fourier_levels = num_fourier_levels
#         self.grid_size = grid_size
        
#         # simplified Fourier feature projection
#         fourier_dim = 2 * pos_dim * num_fourier_levels
#         self.fourier_proj = nn.Linear(fourier_dim, embed_dim // 2)
        
#         # simplified position difference encoding
#         self.position_diff_encoder = nn.Sequential(
#             nn.Linear(pos_dim, embed_dim // 2),
#             nn.GELU()
#         )
        
#         # simplified output projection
#         self.output_proj = nn.Linear(embed_dim, embed_dim)
        
#     def compute_fourier_features(self, positions):
#         """simplified Fourier feature computation"""
#         B, D, S, pos_dim = positions.shape
        
#         # precompute frequencies (better to move into init)
#         if not hasattr(self, 'frequencies'):
#             self.frequencies = 2.0 ** torch.arange(self.num_fourier_levels, device=positions.device)
        
#         # reshape positions
#         positions_flat = positions.view(-1, pos_dim)  # [B*D*S, pos_dim]
        
#         # broadcast multiplication
#         freq_pos = positions_flat.unsqueeze(-1) * self.frequencies.view(1, 1, -1)  # [B*D*S, pos_dim, L]
        
#         # compute sin/cos
#         sin_features = torch.sin(math.pi * freq_pos)
#         cos_features = torch.cos(math.pi * freq_pos)
        
#         # concatenate and reshape
#         fourier_features = torch.cat([sin_features, cos_features], dim=-1)  # [B*D*S, pos_dim, 2*L]
#         fourier_features = fourier_features.view(-1, self.pos_dim * 2 * self.num_fourier_levels)
        
#         return fourier_features.view(B, D, S, -1)
        
#     def compute_grid_neighbors(self, positions):
#         """compute neighborhood using a fixed grid - assumes sampled_points can be arranged into a grid"""
#         B, D, S, _ = positions.shape
        
#         # assume S can form an approximately square grid
#         grid_h = int(math.sqrt(S))
#         grid_w = S // grid_h
        
#         # simplification: only compute differences of adjacent positions
#         # for each point, only consider previous and next neighbors
#         neighbor_diffs = torch.zeros(B, D, S, self.pos_dim, device=positions.device)
        
#         for i in range(S):
#             if i > 0:  # previous neighbor
#                 neighbor_diffs[:, :, i] = positions[:, :, i] - positions[:, :, i-1]
#             elif i < S-1:  # next neighbor
#                 neighbor_diffs[:, :, i] = positions[:, :, i] - positions[:, :, i+1]
                
#         return neighbor_diffs
        
#     def forward(self, positions, channels=None):
#         """
#         Args:
#             positions: [B, direction, sampled_points, pos_dim]
#             channels: [B, direction, sampled_points, channel_dim] (ignored to improve efficiency)
            
#         Returns:
#             position_encoding: [B, direction, sampled_points, embed_dim]
#         """
#         # 1. fast Fourier encoding
#         fourier_features = self.compute_fourier_features(positions)
#         fourier_encoded = self.fourier_proj(fourier_features)
        
#         # 2. simplified neighborhood encoding
#         neighbor_diffs = self.compute_grid_neighbors(positions)
#         neighbor_encoded = self.position_diff_encoder(neighbor_diffs)
        
#         # 3. simple concatenation and projection
#         combined = torch.cat([fourier_encoded, neighbor_encoded], dim=-1)
#         output = self.output_proj(combined)
        
#         return output


# class DirectionAttentionEncoding(nn.Module):
#     """
#     Efficient direction encoding + Subtract Attention

#     Optimization strategy:
#     1. Use precomputed direction template matching
#     2. Simplify Fourier encoding
#     3. Add efficient subtract attention
#     """
    
#     def __init__(self,
#                  dir_dim=3,
#                  embed_dim=64,
#                  num_fourier_levels=2,  # reduce further
#                  num_direction_templates=8,  # use template matching
#                  use_subtract_attention=True):
#         super().__init__()
        
#         self.dir_dim = dir_dim
#         self.embed_dim = embed_dim
#         self.num_fourier_levels = num_fourier_levels
#         self.use_subtract_attention = use_subtract_attention
        
#         # predefined direction templates (8 main directions)
#         templates = torch.tensor([
#             [1, 0, 0], [-1, 0, 0],    # x-axis positive/negative
#             [0, 1, 0], [0, -1, 0],   # y-axis positive/negative
#             [0, 0, 1], [0, 0, -1],   # z-axis positive/negative
#             [1, 1, 0], [1, 0, 1]     # diagonal directions
#         ], dtype=torch.float32)
#         self.register_buffer('direction_templates', F.normalize(templates, p=2, dim=-1))
        
#         # Fourier feature projection
#         fourier_dim = 2 * dir_dim * num_fourier_levels
#         self.fourier_proj = nn.Linear(fourier_dim, embed_dim // 2)
        
#         if use_subtract_attention:
#             # Subtract attention components
#             self.subtract_mlp = nn.Sequential(
#                 nn.Linear(dir_dim, embed_dim // 2),
#                 nn.GELU()
#             )
#             self.value_encoder = nn.Linear(dir_dim, embed_dim // 2)
#         else:
#             # template matching encoding
#             self.template_proj = nn.Linear(num_direction_templates, embed_dim // 2)
        
#         # output projection
#         self.output_proj = nn.Linear(embed_dim, embed_dim)
        
#     def compute_direction_fourier(self, directions):
#         """simplified direction Fourier features"""
#         B, D, S, dir_dim = directions.shape
        
#         if not hasattr(self, 'frequencies'):
#             self.frequencies = 2.0 ** torch.arange(self.num_fourier_levels, device=directions.device)
        
#         directions_flat = directions.view(-1, dir_dim)
#         freq_dir = directions_flat.unsqueeze(-1) * self.frequencies.view(1, 1, -1)
        
#         sin_features = torch.sin(math.pi * freq_dir)
#         cos_features = torch.cos(math.pi * freq_dir)
        
#         fourier_features = torch.cat([sin_features, cos_features], dim=-1)
#         fourier_features = fourier_features.view(-1, dir_dim * 2 * self.num_fourier_levels)
        
#         return fourier_features.view(B, D, S, -1)
        
#     def compute_direction_subtract_attention(self, directions):
#         """subtract attention for directions"""
#         B, D, S, dir_dim = directions.shape
        
#         # use adjacent directions as neighbors (fixed neighborhood)
#         max_neighbors = min(3, S-1)
        
#         # simple neighbor strategy
#         neighbor_indices = []
#         for i in range(S):
#             neighbors = []
#             if i > 0: neighbors.append(i-1)     # previous one
#             if i < S-1: neighbors.append(i+1)   # next one
#             if i > 1: neighbors.append(i-2)     # two before

#             # pad to fixed length
#             while len(neighbors) < max_neighbors:
#                 neighbors.append(neighbors[-1] if neighbors else i)
#             neighbors = neighbors[:max_neighbors]
#             neighbor_indices.append(neighbors)
        
#         neighbor_indices = torch.tensor(neighbor_indices, device=directions.device)
        
#         # extract neighbor directions
#         directions_flat = directions.view(B*D, S, dir_dim)
#         batch_idx = torch.arange(B*D, device=directions.device).view(-1, 1, 1)
#         neighbor_idx = neighbor_indices.unsqueeze(0).expand(B*D, -1, -1)
        
#         neighbor_directions = directions_flat[batch_idx, neighbor_idx]
        
#         # Subtract attention computation
#         Q = directions_flat.unsqueeze(2)  # [BD, S, 1, dir_dim]
#         K = neighbor_directions           # [BD, S, max_neighbors, dir_dim]
        
#         diff = K - Q  # [BD, S, max_neighbors, dir_dim]
        
#         # process differences through MLP
#         attention_scores = self.subtract_mlp(diff).sum(dim=-1)
#         attention_weights = F.softmax(attention_scores, dim=-1)
        
#         # compute values
#         values = self.value_encoder(neighbor_directions)
#         attended_values = (attention_weights.unsqueeze(-1) * values).sum(dim=2)
        
#         return attended_values.view(B, D, S, -1)
        
#     def compute_template_matching(self, directions):
#         """template matching encoding"""
#         B, D, S, _ = directions.shape
        
#         # normalize directions
#         directions_norm = F.normalize(directions, p=2, dim=-1)
#         directions_flat = directions_norm.view(-1, self.dir_dim)
        
#         # compute similarity with templates
#         similarities = torch.mm(directions_flat, self.direction_templates.T)  # [B*D*S, num_templates]
#         similarities = F.softmax(similarities, dim=-1)
        
#         return similarities.view(B, D, S, -1)
        
#     def forward(self, directions):
#         """
#         Args:
#             directions: [B, direction, sampled_points, dir_dim]
            
#         Returns:
#             direction_encoding: [B, direction, sampled_points, embed_dim]
#         """
#         # 1. Fourier encoding
#         fourier_features = self.compute_direction_fourier(directions)
#         fourier_encoded = self.fourier_proj(fourier_features)
        
#         # 2. Subtract attention or template matching
#         if self.use_subtract_attention:
#             spatial_encoded = self.compute_direction_subtract_attention(directions)
#         else:
#             template_similarities = self.compute_template_matching(directions)
#             spatial_encoded = self.template_proj(template_similarities)
        
#         # 3. concatenation and projection
#         combined = torch.cat([fourier_encoded, spatial_encoded], dim=-1)
#         output = self.output_proj(combined)
        
#         return output


# class ChannelAttentionEmbedding(nn.Module):
#     """
#     Efficient channel embedding + Subtract Attention
    
#     Optimization strategy:
#     1. Use a low-rank decomposition approximation
#     2. Add efficient subtract attention
#     3. Remove the complex neighborhood search
#     """
    
#     def __init__(self,
#                  channel_dim=52,
#                  embed_dim=64,
#                  low_rank_dim=16,  # low-rank approximation
#                  use_subtract_attention=True):
#         super().__init__()
        
#         self.channel_dim = channel_dim
#         self.embed_dim = embed_dim
#         self.low_rank_dim = low_rank_dim
#         self.use_subtract_attention = use_subtract_attention
        
#         if use_subtract_attention:
#             # Subtract attention components
#             self.subtract_mlp = nn.Sequential(
#                 nn.Linear(channel_dim, low_rank_dim),
#                 nn.GELU()
#             )
#             self.value_encoder = nn.Linear(channel_dim, embed_dim // 2)
            
#             # base feature encoding
#             self.base_encoder = nn.Sequential(
#                 nn.Linear(channel_dim, low_rank_dim),
#                 nn.GELU(),
#                 nn.Linear(low_rank_dim, embed_dim // 2)
#             )
#         else:
#             # low-rank decomposition: channel_dim -> low_rank_dim -> embed_dim
#             self.low_rank_proj1 = nn.Linear(channel_dim, low_rank_dim)
#             self.low_rank_proj2 = nn.Linear(low_rank_dim, embed_dim)
        
#         # simple nonlinearity
#         self.activation = nn.GELU()
#         self.norm = nn.LayerNorm(embed_dim)
        
#     def compute_channel_subtract_attention(self, channels):
#         """subtract attention for channels"""
#         B, D, S, channel_dim = channels.shape
        
#         # use adjacent channels as neighbors
#         max_neighbors = min(3, S-1)
        
#         # simple neighbor strategy
#         neighbor_indices = []
#         for i in range(S):
#             neighbors = []
#             if i > 0: neighbors.append(i-1)
#             if i < S-1: neighbors.append(i+1)
#             if i > 1: neighbors.append(i-2)
            
#             while len(neighbors) < max_neighbors:
#                 neighbors.append(neighbors[-1] if neighbors else i)
#             neighbors = neighbors[:max_neighbors]
#             neighbor_indices.append(neighbors)
        
#         neighbor_indices = torch.tensor(neighbor_indices, device=channels.device)
        
#         # extract neighbor channels
#         channels_flat = channels.contiguous().view(B*D, S, channel_dim)
#         batch_idx = torch.arange(B*D, device=channels.device).view(-1, 1, 1)
#         neighbor_idx = neighbor_indices.unsqueeze(0).expand(B*D, -1, -1)
        
#         neighbor_channels = channels_flat[batch_idx, neighbor_idx]
        
#         # Subtract attention computation
#         Q = channels_flat.unsqueeze(2)  # [BD, S, 1, channel_dim]
#         K = neighbor_channels           # [BD, S, max_neighbors, channel_dim]
        
#         diff = K - Q  # [BD, S, max_neighbors, channel_dim]
        
#         # process differences through MLP
#         attention_scores = self.subtract_mlp(diff).sum(dim=-1)
#         attention_weights = F.softmax(attention_scores, dim=-1)
        
#         # compute values
#         values = self.value_encoder(neighbor_channels)
#         attended_values = (attention_weights.unsqueeze(-1) * values).sum(dim=2)
        
#         return attended_values.view(B, D, S, -1)
        
#     def forward(self, channels):
#         """
#         Args:
#             channels: [B, direction, sampled_points, channel_dim]
            
#         Returns:
#             channel_embedding: [B, direction, sampled_points, embed_dim]
#         """
#         if self.use_subtract_attention:
#             # base encoding
#             base_features = self.base_encoder(channels)
            
#             # Subtract attention encoding
#             attention_features = self.compute_channel_subtract_attention(channels)
            
#             # concatenation
#             combined = torch.cat([base_features, attention_features], dim=-1)
#             output = self.norm(combined)
#         else:
#             # low-rank projection
#             x = self.low_rank_proj1(channels)
#             x = self.activation(x)
#             x = self.low_rank_proj2(x)
#             output = self.norm(x)
        
#         return output

# class NeighborhoodAwarePositionalEncoding(nn.Module):
#     """
#     Efficient positional encoding - removes time-consuming neighborhood search and complex MLP

#     Optimization strategy:
#     1. Use a fixed grid neighborhood instead of dynamic search
#     2. Simplify the number of Fourier encoding layers
#     3. Remove the complex attention mechanism
#     4. Use a simpler MLP structure
#     """
    
#     def __init__(self, 
#                  pos_dim=3,
#                  embed_dim=64,
#                  num_fourier_levels=3,  # reduce Fourier layers
#                  grid_size=3):          # use fixed 3x3 grid neighborhood
#         super().__init__()
        
#         self.pos_dim = pos_dim
#         self.embed_dim = embed_dim
#         self.num_fourier_levels = num_fourier_levels
#         self.grid_size = grid_size
        
#         # simplified Fourier feature projection
#         fourier_dim = 2 * pos_dim * num_fourier_levels
#         self.fourier_proj = nn.Linear(fourier_dim, embed_dim // 2)
        
#         # simplified position difference encoding
#         self.position_diff_encoder = nn.Sequential(
#             nn.Linear(pos_dim, embed_dim // 2),
#             nn.GELU()
#         )
        
#         # simplified output projection
#         self.output_proj = nn.Linear(embed_dim, embed_dim)
        
#     def compute_fourier_features(self, positions):
#         """simplified Fourier feature computation"""
#         B, D, S, pos_dim = positions.shape
        
#         # precompute frequencies (better to move into init)
#         if not hasattr(self, 'frequencies'):
#             self.frequencies = 2.0 ** torch.arange(self.num_fourier_levels, device=positions.device)
        
#         # reshape positions
#         positions_flat = positions.view(-1, pos_dim)  # [B*D*S, pos_dim]
        
#         # broadcast multiplication
#         freq_pos = positions_flat.unsqueeze(-1) * self.frequencies.view(1, 1, -1)  # [B*D*S, pos_dim, L]
        
#         # compute sin/cos
#         sin_features = torch.sin(math.pi * freq_pos)
#         cos_features = torch.cos(math.pi * freq_pos)
        
#         # concatenate and reshape
#         fourier_features = torch.cat([sin_features, cos_features], dim=-1)  # [B*D*S, pos_dim, 2*L]
#         fourier_features = fourier_features.view(-1, self.pos_dim * 2 * self.num_fourier_levels)
        
#         return fourier_features.view(B, D, S, -1)
        
#     def compute_grid_neighbors(self, positions):
#         """compute neighborhood using a fixed grid - assumes sampled_points can be arranged into a grid"""
#         B, D, S, _ = positions.shape
        
#         # assume S can form an approximately square grid
#         grid_h = int(math.sqrt(S))
#         grid_w = S // grid_h
        
#         # simplification: only compute differences of adjacent positions
#         # for each point, only consider previous and next neighbors
#         neighbor_diffs = torch.zeros(B, D, S, self.pos_dim, device=positions.device)
        
#         for i in range(S):
#             if i > 0:  # previous neighbor
#                 neighbor_diffs[:, :, i] = positions[:, :, i] - positions[:, :, i-1]
#             elif i < S-1:  # next neighbor
#                 neighbor_diffs[:, :, i] = positions[:, :, i] - positions[:, :, i+1]
                
#         return neighbor_diffs
        
#     def forward(self, positions, channels=None):
#         """
#         Args:
#             positions: [B, direction, sampled_points, pos_dim]
#             channels: [B, direction, sampled_points, channel_dim] (ignored to improve efficiency)
            
#         Returns:
#             position_encoding: [B, direction, sampled_points, embed_dim]
#         """
#         # 1. fast Fourier encoding
#         fourier_features = self.compute_fourier_features(positions)
#         fourier_encoded = self.fourier_proj(fourier_features)
        
#         # 2. simplified neighborhood encoding
#         neighbor_diffs = self.compute_grid_neighbors(positions)
#         neighbor_encoded = self.position_diff_encoder(neighbor_diffs)
        
#         # 3. simple concatenation and projection
#         combined = torch.cat([fourier_encoded, neighbor_encoded], dim=-1)
#         output = self.output_proj(combined)
        
#         return output


# class DirectionAttentionEncoding(nn.Module):
#     """
#     Efficient direction encoding + Subtract Attention

#     Optimization strategy:
#     1. Use precomputed direction template matching
#     2. Simplify Fourier encoding
#     3. Add efficient subtract attention
#     """
    
#     def __init__(self,
#                  dir_dim=3,
#                  embed_dim=64,
#                  num_fourier_levels=2,  # reduce further
#                  num_direction_templates=8,  # use template matching
#                  use_subtract_attention=True):
#         super().__init__()
        
#         self.dir_dim = dir_dim
#         self.embed_dim = embed_dim
#         self.num_fourier_levels = num_fourier_levels
#         self.use_subtract_attention = use_subtract_attention
        
#         # predefined direction templates (8 main directions)
#         templates = torch.tensor([
#             [1, 0, 0], [-1, 0, 0],    # x-axis positive/negative
#             [0, 1, 0], [0, -1, 0],   # y-axis positive/negative
#             [0, 0, 1], [0, 0, -1],   # z-axis positive/negative
#             [1, 1, 0], [1, 0, 1]     # diagonal directions
#         ], dtype=torch.float32)
#         self.register_buffer('direction_templates', F.normalize(templates, p=2, dim=-1))
        
#         # Fourier feature projection
#         fourier_dim = 2 * dir_dim * num_fourier_levels
#         self.fourier_proj = nn.Linear(fourier_dim, embed_dim // 2)
        
#         if use_subtract_attention:
#             # Subtract attention components
#             self.subtract_mlp = nn.Sequential(
#                 nn.Linear(dir_dim, embed_dim // 2),
#                 nn.GELU()
#             )
#             self.value_encoder = nn.Linear(dir_dim, embed_dim // 2)
#         else:
#             # template matching encoding
#             self.template_proj = nn.Linear(num_direction_templates, embed_dim // 2)
        
#         # output projection
#         self.output_proj = nn.Linear(embed_dim, embed_dim)
        
#     def compute_direction_fourier(self, directions):
#         """simplified direction Fourier features"""
#         B, D, S, dir_dim = directions.shape
        
#         if not hasattr(self, 'frequencies'):
#             self.frequencies = 2.0 ** torch.arange(self.num_fourier_levels, device=directions.device)
        
#         directions_flat = directions.view(-1, dir_dim)
#         freq_dir = directions_flat.unsqueeze(-1) * self.frequencies.view(1, 1, -1)
        
#         sin_features = torch.sin(math.pi * freq_dir)
#         cos_features = torch.cos(math.pi * freq_dir)
        
#         fourier_features = torch.cat([sin_features, cos_features], dim=-1)
#         fourier_features = fourier_features.view(-1, dir_dim * 2 * self.num_fourier_levels)
        
#         return fourier_features.view(B, D, S, -1)
        
#     def compute_direction_subtract_attention(self, directions):
#         """subtract attention for directions"""
#         B, D, S, dir_dim = directions.shape
        
#         # use adjacent directions as neighbors (fixed neighborhood)
#         max_neighbors = min(3, S-1)
        
#         # simple neighbor strategy
#         neighbor_indices = []
#         for i in range(S):
#             neighbors = []
#             if i > 0: neighbors.append(i-1)     # previous one
#             if i < S-1: neighbors.append(i+1)   # next one
#             if i > 1: neighbors.append(i-2)     # two before

#             # pad to fixed length
#             while len(neighbors) < max_neighbors:
#                 neighbors.append(neighbors[-1] if neighbors else i)
#             neighbors = neighbors[:max_neighbors]
#             neighbor_indices.append(neighbors)
        
#         neighbor_indices = torch.tensor(neighbor_indices, device=directions.device)
        
#         # extract neighbor directions
#         directions_flat = directions.view(B*D, S, dir_dim)
#         batch_idx = torch.arange(B*D, device=directions.device).view(-1, 1, 1)
#         neighbor_idx = neighbor_indices.unsqueeze(0).expand(B*D, -1, -1)
        
#         neighbor_directions = directions_flat[batch_idx, neighbor_idx]
        
#         # Subtract attention computation
#         Q = directions_flat.unsqueeze(2)  # [BD, S, 1, dir_dim]
#         K = neighbor_directions           # [BD, S, max_neighbors, dir_dim]
        
#         diff = K - Q  # [BD, S, max_neighbors, dir_dim]
        
#         # process differences through MLP
#         attention_scores = self.subtract_mlp(diff).sum(dim=-1)
#         attention_weights = F.softmax(attention_scores, dim=-1)
        
#         # compute values
#         values = self.value_encoder(neighbor_directions)
#         attended_values = (attention_weights.unsqueeze(-1) * values).sum(dim=2)
        
#         return attended_values.view(B, D, S, -1)
        
#     def compute_template_matching(self, directions):
#         """template matching encoding"""
#         B, D, S, _ = directions.shape
        
#         # normalize directions
#         directions_norm = F.normalize(directions, p=2, dim=-1)
#         directions_flat = directions_norm.view(-1, self.dir_dim)
        
#         # compute similarity with templates
#         similarities = torch.mm(directions_flat, self.direction_templates.T)  # [B*D*S, num_templates]
#         similarities = F.softmax(similarities, dim=-1)
        
#         return similarities.view(B, D, S, -1)
        
#     def forward(self, directions):
#         """
#         Args:
#             directions: [B, direction, sampled_points, dir_dim]
            
#         Returns:
#             direction_encoding: [B, direction, sampled_points, embed_dim]
#         """
#         # 1. Fourier encoding
#         fourier_features = self.compute_direction_fourier(directions)
#         fourier_encoded = self.fourier_proj(fourier_features)
        
#         # 2. Subtract attention or template matching
#         if self.use_subtract_attention:
#             spatial_encoded = self.compute_direction_subtract_attention(directions)
#         else:
#             template_similarities = self.compute_template_matching(directions)
#             spatial_encoded = self.template_proj(template_similarities)
        
#         # 3. concatenation and projection
#         combined = torch.cat([fourier_encoded, spatial_encoded], dim=-1)
#         output = self.output_proj(combined)
        
#         return output


# class ChannelAttentionEmbedding(nn.Module):
#     """
#     Efficient channel embedding + Subtract Attention
    
#     Optimization strategy:
#     1. Use a low-rank decomposition approximation
#     2. Add efficient subtract attention
#     3. Remove the complex neighborhood search
#     """
    
#     def __init__(self,
#                  channel_dim=52,
#                  embed_dim=64,
#                  low_rank_dim=16,  # low-rank approximation
#                  use_subtract_attention=True):
#         super().__init__()
        
#         self.channel_dim = channel_dim
#         self.embed_dim = embed_dim
#         self.low_rank_dim = low_rank_dim
#         self.use_subtract_attention = use_subtract_attention
        
#         if use_subtract_attention:
#             # Subtract attention components
#             self.subtract_mlp = nn.Sequential(
#                 nn.Linear(channel_dim, low_rank_dim),
#                 nn.GELU()
#             )
#             self.value_encoder = nn.Linear(channel_dim, embed_dim // 2)
            
#             # base feature encoding
#             self.base_encoder = nn.Sequential(
#                 nn.Linear(channel_dim, low_rank_dim),
#                 nn.GELU(),
#                 nn.Linear(low_rank_dim, embed_dim // 2)
#             )
#         else:
#             # low-rank decomposition: channel_dim -> low_rank_dim -> embed_dim
#             self.low_rank_proj1 = nn.Linear(channel_dim, low_rank_dim)
#             self.low_rank_proj2 = nn.Linear(low_rank_dim, embed_dim)
        
#         # simple nonlinearity
#         self.activation = nn.GELU()
#         self.norm = nn.LayerNorm(embed_dim)
        
#     def compute_channel_subtract_attention(self, channels):
#         """subtract attention for channels"""
#         B, D, S, channel_dim = channels.shape
        
#         # use adjacent channels as neighbors
#         max_neighbors = min(3, S-1)
        
#         # simple neighbor strategy
#         neighbor_indices = []
#         for i in range(S):
#             neighbors = []
#             if i > 0: neighbors.append(i-1)
#             if i < S-1: neighbors.append(i+1)
#             if i > 1: neighbors.append(i-2)
            
#             while len(neighbors) < max_neighbors:
#                 neighbors.append(neighbors[-1] if neighbors else i)
#             neighbors = neighbors[:max_neighbors]
#             neighbor_indices.append(neighbors)
        
#         neighbor_indices = torch.tensor(neighbor_indices, device=channels.device)
        
#         # extract neighbor channels
#         channels_flat = channels.contiguous().view(B*D, S, channel_dim)
#         batch_idx = torch.arange(B*D, device=channels.device).view(-1, 1, 1)
#         neighbor_idx = neighbor_indices.unsqueeze(0).expand(B*D, -1, -1)
        
#         neighbor_channels = channels_flat[batch_idx, neighbor_idx]
        
#         # Subtract attention computation
#         Q = channels_flat.unsqueeze(2)  # [BD, S, 1, channel_dim]
#         K = neighbor_channels           # [BD, S, max_neighbors, channel_dim]
        
#         diff = K - Q  # [BD, S, max_neighbors, channel_dim]
        
#         # process differences through MLP
#         attention_scores = self.subtract_mlp(diff).sum(dim=-1)
#         attention_weights = F.softmax(attention_scores, dim=-1)
        
#         # compute values
#         values = self.value_encoder(neighbor_channels)
#         attended_values = (attention_weights.unsqueeze(-1) * values).sum(dim=2)
        
#         return attended_values.view(B, D, S, -1)
        
#     def forward(self, channels):
#         """
#         Args:
#             channels: [B, direction, sampled_points, channel_dim]
            
#         Returns:
#             channel_embedding: [B, direction, sampled_points, embed_dim]
#         """
#         if self.use_subtract_attention:
#             # base encoding
#             base_features = self.base_encoder(channels)
            
#             # Subtract attention encoding
#             attention_features = self.compute_channel_subtract_attention(channels)
            
#             # concatenation
#             combined = torch.cat([base_features, attention_features], dim=-1)
#             output = self.norm(combined)
#         else:
#             # low-rank projection
#             x = self.low_rank_proj1(channels)
#             x = self.activation(x)
#             x = self.low_rank_proj2(x)
#             output = self.norm(x)
        
#         return output

    

class Embedder():
    """positional encoding
    """
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.create_embedding_fn()

    def create_embedding_fn(self):
        embed_fns = []
        d = self.kwargs['input_dims']    # input dimension of gamma
        out_dim = 0

        if self.kwargs['include_input']:
            embed_fns.append(lambda x : x)
            out_dim += d

        max_freq = self.kwargs['max_freq_log2']    # L-1, 10-1 by default
        N_freqs = self.kwargs['num_freqs']         # L


        if self.kwargs['log_sampling']:
            freq_bands = 2.**torch.linspace(0., max_freq, steps=N_freqs)  #2^[0,1,...,L-1]
        else:
            freq_bands = torch.linspace(2.**0., 2.**max_freq, steps=N_freqs)

        for freq in freq_bands:
            for p_fn in self.kwargs['periodic_fns']:
                embed_fns.append(lambda x, p_fn=p_fn, freq=freq: p_fn(x * freq))  # PE + gaussian_noise
                out_dim += d

        self.embed_fns = embed_fns
        self.out_dim = out_dim

    def embed(self, inputs):
        """return: gamma(input)
        """
        return torch.cat([fn(inputs + 1e-3) for fn in self.embed_fns], -1)
    





def get_embedder(multires, is_embeded=True, input_dims=3):
    """get positional encoding function

    Parameters
    ----------
    multires : log2 of max freq for positional encoding, i.e., (L-1)
    i : set 1 for default positional encoding, 0 for none
    input_dims : input dimension of gamma


    Returns
    -------
        embedding function; output_dims
    """
    if is_embeded == False:
        return nn.Identity(), input_dims

    embed_kwargs = {
                'include_input' : False,
                'input_dims' : input_dims,
                'max_freq_log2' : multires-1,
                'num_freqs' : multires,
                'log_sampling' : True,
                'periodic_fns' : [torch.sin, torch.cos],
    }

    embedder_obj = Embedder(**embed_kwargs)
    embed = lambda x, eo=embedder_obj : eo.embed(x)
    return embed, embedder_obj.out_dim  # PE