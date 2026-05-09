import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch import Tensor

import math
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import os
import re
import pandas as pd
import xarray as xr
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing
import pickle

MERRA2_PRESSURES = torch.tensor(
            [0.01, 0.02, 0.0327, 0.0476, 0.066, 0.0893, 0.1197, 0.1595, 0.2113, 
            0.2785, 0.365, 0.4758, 0.6168, 0.7951, 1.0194, 1.3005, 1.6508, 
            2.0850, 2.6202, 3.2764, 4.0766, 5.0468, 6.2168, 7.6198, 9.2929, 
            11.2769, 13.6434, 16.4571, 19.7916, 23.7304, 28.3678, 33.8100, 
            40.1754, 47.6439, 56.3879, 66.6034, 78.5123, 92.3657, 108.663, 
            127.837, 150.393, 176.930, 208.152, 244.875, 288.152, 337.500, 
            412.500, 450.000, 487.500, 525.000, 562.500, 600.000, 637.500, 
            675.000, 700.000, 725.000, 750.000, 775.000, 800.000, 820.000, 
            820.000, 835.000, 850.000, 865.000, 880.000, 895.000, 910.000, 
            925.000, 940.000, 955.000, 970.000, 985.000], dtype=torch.float32
        )

class PressureEncoder(nn.Module):
    """Pressure-aware positional encoder with atmospheric-physics structure."""
    def __init__(self, d_model: int, pressure_levels: Tensor, max_len=100):
        super().__init__()
        # Log-pressure features for atmospheric-physics-aware encoding
        # log_p = torch.log(pressure_levels).unsqueeze(-1)
        self.logp_embed = nn.Linear(1, d_model)
        
        # # Inter-layer pressure-difference features
        # p_diff = pressure_levels.diff(prepend=pressure_levels[0:1])
        
    def forward(self, x: Tensor, pressures: Tensor) -> Tensor:
        # Log-pressure embedding
        logp_feat = self.logp_embed(torch.log(pressures).unsqueeze(-1))
        
        # # Inter-layer pressure-gradient features
        # pad_pressures = nn.functional.pad(pressures, (0, 0, 1, 0))
        # p_diffs = pad_pressures.diff(dim=1)
        # pdiff_feat = self.pdiff_embed(p_diffs)
        
        # Combine the physical features into the positional encoding
        return x + logp_feat

class VerticalTransformer(nn.Module):
    """Vertical-structure encoder for aerosol physical properties."""
    def __init__(self, input_dim, d_model, nhead, num_layers, pressure_levels, dropout_rate=0):
        super().__init__()
        self.input_fc = nn.Linear(input_dim, d_model)
        
        # Load the MERRA-2 pressure-level data (72 levels)
        self.pressure_levels = pressure_levels
        
        # Physics-enhanced positional encoding
        self.pos_encoder = PressureEncoder(d_model, self.pressure_levels)
        
        # Adaptive vertical-depth Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=d_model*4, 
            dropout=dropout_rate, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Vertical feature aggregator
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        
    def forward(self, x: Tensor, pressures: Tensor) -> Tensor:
        """Input shape: [batch, layers, features]."""
        x = self.input_fc(x)
        x = self.pos_encoder(x, pressures)
        x = self.transformer(x)
        x = x.permute(0, 2, 1)  # [batch, channels, layers]
        return self.adaptive_pool(x).squeeze(-1)

# Planar feature encoder
class PlanarTransformerEncoder(nn.Module):
    """
    Use a Transformer to encode planar features and capture interactions among them.
    """
    def __init__(self, num_features=14, d_model=128, nhead=8, num_layers=2, dim_feedforward=512):
        super().__init__()
        self.d_model = d_model
        
        self.feature_embedder = nn.Linear(1, d_model)
        
        self.pos_encoder = nn.Parameter(torch.randn(1, num_features, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=dim_feedforward,
            batch_first=True, norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)

        self.aggregation_mlp = nn.Sequential(
            nn.Linear(num_features * d_model, dim_feedforward), # 1408 -> 512
            nn.LayerNorm(dim_feedforward), 
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model) # 512 -> 128
        )
        
    def forward(self, x: Tensor) -> Tensor:
        # Input x shape: [batch, 11]
        
        # [batch, 11] -> [batch, 11, 1]
        x = x.unsqueeze(-1) 
        # [batch, 11, 1] -> [batch, 11, d_model]
        x = self.feature_embedder(x)
        
        x = x + self.pos_encoder
        
        x = self.transformer_encoder(x)
        
        # Average over the sequence dimension (11 features) to obtain a single global vector
        # [batch, 11, d_model] -> [batch, d_model]
        # x = x.mean(dim=1)

        # [batch, 11, d_model] -> [batch, 11 * d_model]
        x = x.flatten(start_dim=1)
        
        # [batch, 11 * d_model] -> [batch, d_model]
        x = self.aggregation_mlp(x)
        
        return x

class HybridRadiationModel(nn.Module):
    """Physically constrained two-stream Transformer radiation model."""
    def __init__(self, device, dropout_rate=0.1):
        super().__init__()
        # ERA5 atmospheric-profile branch
        self.era5_branch = VerticalTransformer(
            input_dim=4,  
            d_model=128,
            nhead=8,
            num_layers=4,
            pressure_levels=torch.flip(torch.tensor([1,2,3,5,7,10,20,30,50,70,100,125,
                                          150,175,200,225,250,300,350,400,450,
                                          500,550,600,650,700,750,775,800,825,
                                          850,875,900,925,950,975,1000]), dims=[0]).to(device), 
            dropout_rate = dropout_rate
        )
        
        # MERRA-2 aerosol branch
        self.merra2_branch = VerticalTransformer(
            input_dim=7, 
            d_model=128,
            nhead=8,
            num_layers=4,
            pressure_levels=MERRA2_PRESSURES.to(device), 
            dropout_rate = dropout_rate
        )
        
        # # Planar feature encoder

        self.planar_encoder = PlanarTransformerEncoder(
            num_features=9, # The original design used 14 features; this version removes longitude, latitude, RZA, VZA, and Clear Fraction
            d_model=128,
            nhead=8,
            num_layers=2
        )

        # Modality-embedding tokens for feature fusion
        self.modality_embeddings = nn.Parameter(torch.randn(1, 3, 128))
        
        # # Feature-fusion module
        #     nn.TransformerEncoderLayer(128*3, 8, dim_feedforward=1024, 

        # Feature fusion without direct concatenation
        fusion_layer = nn.TransformerEncoderLayer(
            d_model=128, 
            nhead=8, 
            dim_feedforward=512, # With d_model=128, an FFN dimension of 512 is a reasonable choice
            batch_first=True,
            norm_first=True
        )
        self.fusion_encoder = nn.TransformerEncoder(fusion_layer, num_layers=2)

        # # Decoder module (radiative-flux-specific decoder), suitable only for concatenation-based fusion
        # decoder_layer = nn.TransformerDecoderLayer(
        #     d_model=128 * 3,
        #     nhead=8,
        #     dim_feedforward=1024,
        #     batch_first=True
        # # Learnable query vectors (decoder target embeddings)

        self.sw_query = nn.Parameter(torch.randn(1, 1, 128))
        self.lw_query = nn.Parameter(torch.randn(1, 1, 128))

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=128,
            nhead=8,
            dim_feedforward=512,
            batch_first=True,
            norm_first=True
        )
        self.radiation_decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)
        
        
        # Radiative-output heads
        self.sw_head = nn.Sequential(
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1),
        )
        self.lw_delta_head = nn.Sequential(
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1)  # Longwave flux
        )
    
    #     # Process the vertical structure
        
    #     # Encode planar features

    #     # Concatenate features and apply fusion encoding
        
    #     # Decoding step: decode SW and LW separately
        
    #     # Shortwave-radiation decoding
    #     )  # [batch, 1, 384]
        
    #     # Longwave-radiation decoding
    #     )  # [batch, 1, 384]
        
    #     # Radiative-flux prediction

    #     # Residual constraint based on the Stefan-Boltzmann law
        
    
    # Legacy forward-pass path without the decoder
    def forward(self, era5_data, merra2_data, planar_feats, sst_k):
        """Expected inputs:
        era5_data: [batch, 37, 4]  (temp+humidity+ozone)
        merra2_data: [batch, 72, 7] (dust+bc)
        planar_feats: [batch, N] (SST,SZA,AOD...)
        """
        # Process vertical structure
        era5_emb = self.era5_branch(era5_data, self.era5_branch.pressure_levels)
        merra2_emb = self.merra2_branch(merra2_data, self.merra2_branch.pressure_levels)
        
        # Encode planar features
        planar_emb = self.planar_encoder(planar_feats)

        # Decoder-aware encoded fusion
        fusion_input = torch.stack([era5_emb, merra2_emb, planar_emb], dim=1)
        fusion_input = fusion_input + self.modality_embeddings
        fused_memory = self.fusion_encoder(fusion_input)

        # Use the decoder to extract task-specific context ---
        batch_size = fused_memory.size(0)

        # a. Decode context for the shortwave task
        sw_context = self.radiation_decoder(
            tgt=self.sw_query.repeat(batch_size, 1, 1),
            memory=fused_memory
        ) # 输出形状: [batch, 1, 128]

        # b. Decode context for the longwave task
        lw_context = self.radiation_decoder(
            tgt=self.lw_query.repeat(batch_size, 1, 1),
            memory=fused_memory
        ) # 输出形状: [batch, 1, 128]

        # Predict with the task-specific contexts
        sw_output = self.sw_head(sw_context.squeeze(1))
        lw_delta  = self.lw_delta_head(lw_context.squeeze(1))
        
        # # Cross-modality fusion (pure concatenation version)

        # # 带编码的融合，不采用decoder
        # fused_output = self.fusion_encoder(fusion_input)

        # # 辐射通量预测
        # sw_output = self.sw_head(context)      # 短波通量
        # lw_delta  = self.lw_delta_head(context)      # 长波通量残差

        

        # 基于斯蒂芬-玻尔兹曼定律的残差约束
        lw_delta = F.relu(lw_delta) 
        sigma = 5.67e-8
        lw_base = sigma * (sst_k.unsqueeze(1) ** 4)
        lw_output = lw_base - lw_delta
        
        return sw_output, lw_output

