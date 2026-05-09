#!/opt/conda/bin/python
"""
Source script: P5_constrain_model_train.py
Purpose: Train the main constrained CSRFormer model used for evaluation and inference.
Upstream inputs: LMDB training datasets, normalization statistics, and model hyperparameters.
Downstream outputs: Trained checkpoints, logs, and validation outputs.
External data locations: This script keeps the original hard-coded paths from the source file.
"""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
LIB_DIR = ROOT_DIR / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

RUN_AS_SCRIPT = __name__ == "__main__"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torch import Tensor
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR, CosineAnnealingWarmRestarts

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
from tqdm import tqdm
from matplotlib import pyplot as plt

from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error

from Dataloader_level import create_dataloader, compute_dataset_statistics, NormalizationTransform, VerticalDataCollator
from LMDB_loader import create_lmdb_dataloader, LMDBRadiationDataset
from model import HybridRadiationModel

from accelerate import Accelerator
# device = 'cuda:0'

cuda_path = '/usr/local/cuda-12.5'
os.environ["ACCELERATE_USE_DEEPSPEED"] = "false"
os.environ["DEEPSPEED_ZERO_STAGE"] = "0"  # Disable DeepSpeed Zero optimization
os.environ["CUDA_HOME"] = cuda_path

def contains_nan(tensor):
    """Check whether a tensor contains NaN values"""
    return torch.isnan(tensor).any().item()

def contains_inf(tensor):
    """Check whether a tensor contains Inf values"""
    return torch.isinf(tensor).any().item()

def is_valid_batch(batch):
    """Check whether all tensors in the batch are valid (no NaN or Inf)"""
    for key in ['era5_vertical', 'merra2_vertical', 'planar', 'targets']:
        if contains_nan(batch[key]) or contains_inf(batch[key]):
            return False
    return True

def weighted_loss(output_sw, target_sw, solar_down):
    # Define the high-radiation threshold
    high_rad_mask = (solar_down >= 800)  # 800 W/m²
    
    # Base MSE loss
    base_loss = F.mse_loss(output_sw, target_sw, reduction='none')
    
    # Double the weight for high-radiation regions
    weights = torch.where(high_rad_mask, 2.0, 1.0)
    
    return (base_loss * weights).mean()

class WeightedMSEWithAlbedoPenalty(nn.Module):
    """
    A custom loss function that includes:
    1. 1. weighted MSE loss terms for shortwave and longwave outputs.
    2. 2. a physical penalty that constrains shortwave albedo to the range [lower_bound, upper_bound].
    """
    def __init__(self, sw_weight=3, lw_weight=7, lambda_phys=0.5, albedo_weight=2, flux_weight = 3, 
                 albedo_lower_bound=0.01, albedo_upper_bound=0.4):
        """
        Initializer
        Args:
            sw_weight (float): Weight for the shortwave MSE term.
            lw_weight (float): Weight for the longwave MSE term.
            lambda_phys (float): Hyperparameter controlling the physical-penalty term.
            albedo_lower_bound (float): Lower albedo bound used by the physical constraint.
            albedo_upper_bound (float): Upper albedo bound used by the physical constraint.
        """
        super().__init__()
        self.mse_loss = nn.MSELoss()
        self.sw_weight = sw_weight
        self.lw_weight = lw_weight
        self.albedo_weight = albedo_weight
        self.flux_weight = flux_weight
        self.lambda_phys = lambda_phys
        self.lower_bound = albedo_lower_bound
        self.upper_bound = albedo_upper_bound



    def forward(self, output_sw, target_sw, output_lw, target_lw, sw_in, stats):
        loss_sw = weighted_loss(output_sw, target_sw, sw_in)
        loss_lw = self.mse_loss(output_lw, target_lw)
        weighted_mse_loss = self.sw_weight * loss_sw + self.lw_weight * loss_lw
        
        safe_sw_in = torch.where(sw_in > 1e-6, sw_in, torch.tensor(1.0, device=sw_in.device))
        output_sw = output_sw * stats['targets'][1][0] + stats['targets'][0][0]
        target_sw = target_sw * stats['targets'][1][0] + stats['targets'][0][0]

        predicted_albedo = output_sw / safe_sw_in.unsqueeze(1)
        true_albedo = target_sw / safe_sw_in.unsqueeze(1)
        penalty_lower = F.relu(self.lower_bound - predicted_albedo)
        penalty_upper = F.relu(predicted_albedo - self.upper_bound)

        physical_penalty_loss = (penalty_lower + penalty_upper).mean()

        loss_albedo = self.mse_loss(predicted_albedo, true_albedo)

        flux_aware_error = (predicted_albedo - true_albedo)**2 * safe_sw_in.unsqueeze(1)
        loss_flux_weighted = flux_aware_error.mean()

        total_loss = (weighted_mse_loss 
                     + self.lambda_phys * physical_penalty_loss 
                     + self.albedo_weight * loss_albedo 
                     + self.flux_weight * loss_flux_weighted)
        
        
        
        return (total_loss, loss_sw, loss_lw,physical_penalty_loss, loss_albedo,loss_flux_weighted)

class TrainingTracker:
    """Simple class for tracking training state that must be saved in checkpoints."""
    def __init__(self):
        self.epoch = 0

    def state_dict(self):
        # Define how to save the state as a dictionary
        return {
            "epoch": self.epoch,
        }

    def load_state_dict(self, state_dict):
        # Define how to load the state from a dictionary
        self.epoch = state_dict["epoch"]

path_model = "/work10/boyang/LW_Clear_Sky_ML_Program/model/model_dropout_decay_without_location/"
if not os.path.exists(path_model):
    os.makedirs(path_model)
path_validation = "/work13/boyang/LW_Clear_Sky_ML_Program/validation/"

lmdb_path_2019 = '/work10/boyang/LW_Clear_Sky_ML_Program/train_data/dataset_2019_clear.lmdb'
lmdb_path_2020 = '/work10/boyang/LW_Clear_Sky_ML_Program/train_data/dataset_2020_clear.lmdb' 
stats_path = '/work10/boyang/LW_Clear_Sky_ML_Program/train_data/dataset_clear_stats.pkl'

dataset_2019_raw = LMDBRadiationDataset(lmdb_path=lmdb_path_2019, transform=None)
dataset_2020_raw = LMDBRadiationDataset(lmdb_path=lmdb_path_2020, transform=None)

full_raw_dataset = ConcatDataset([dataset_2019_raw, dataset_2020_raw])
print(f"Successfully concatenated datasets, total sample count: {len(full_raw_dataset)}")

if os.path.exists(stats_path):
    print("Loading saved statistics...")
    with open(stats_path, 'rb') as f:
        stats = pickle.load(f)
else:
    print("Computing new statistics...")
    temp_loader = DataLoader(
        full_raw_dataset,
        batch_size=128,
        shuffle=False, # No shuffling is needed when computing statistics
        num_workers=8,
        collate_fn=VerticalDataCollator()
    )
    stats = compute_dataset_statistics(temp_loader)
    # Save statistics for later reuse
    with open(stats_path, 'wb') as f:
        pickle.dump(stats, f)
    print("Statistics saved")

transform = NormalizationTransform(stats)
dataset_2019_transformed = LMDBRadiationDataset(lmdb_path=lmdb_path_2019, transform=transform)
dataset_2020_transformed = LMDBRadiationDataset(lmdb_path=lmdb_path_2020, transform=transform)
dataset_transformed = ConcatDataset([dataset_2019_transformed, dataset_2020_transformed])


#     batch_size=128,
#     num_workers=8
# )

#         stats = pickle.load(f)
# else:
#         batch_size=128,
#         num_workers=8
#     )
#     stats = compute_dataset_statistics(train_loader)
#     # Save statistics for later reuse
#         pickle.dump(stats, f)
# # stats = compute_dataset_statistics(train_loader)
# transform = NormalizationTransform(stats)

#     batch_size=128,
#     num_workers=8, 
#     transform=transform,
# )

train_size = int(0.8 * len(dataset_transformed))
valid_size = len(dataset_transformed) - train_size

train_indices_path = "/work10/boyang/LW_Clear_Sky_ML_Program/train_data/train_indices.pkl"
valid_indices_path = "/work10/boyang/LW_Clear_Sky_ML_Program/train_data/valid_indices.pkl"
if os.path.exists(valid_indices_path):
    print("Loading saved training and validation indices...")
    with open(train_indices_path, 'rb') as f:
        train_indices = pickle.load(f)
    with open(valid_indices_path, 'rb') as f:
        valid_indices = pickle.load(f)
    train_dataset = torch.utils.data.Subset(dataset_transformed, train_indices)
    valid_dataset = torch.utils.data.Subset(dataset_transformed, valid_indices)
else:
    print("Creating new training and validation indices...")
    train_dataset, valid_dataset = torch.utils.data.random_split(dataset_transformed, [train_size, valid_size])

    train_indices = train_dataset.indices
    valid_indices = valid_dataset.indices

    with open("/work10/boyang/LW_Clear_Sky_ML_Program/train_data/train_indices.pkl", "wb") as f:
        pickle.dump(train_indices, f)
        
    with open("/work10/boyang/LW_Clear_Sky_ML_Program/train_data/valid_indices.pkl", "wb") as f:
        pickle.dump(valid_indices, f)

# dataset_transformed = train_loader_transformed.dataset
# train_size = int(0.8 * len(dataset_transformed))
# valid_size = len(dataset_transformed) - train_size

# train_dataset, valid_dataset = torch.utils.data.random_split(dataset_transformed, [train_size, valid_size])

# Create the data loaders for the training and validation sets
batch_size = 128
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,  # Shuffle the training set
    num_workers=8,
    collate_fn=VerticalDataCollator(), 
    pin_memory=True) 

valid_loader = DataLoader(
    valid_dataset,
    batch_size=batch_size,
    shuffle=False,  # Do not shuffle the validation set
    num_workers=8,
    collate_fn=VerticalDataCollator(), 
    pin_memory=True 
)



# Assuming your model and loss function classes are defined elsewhere

def train_multi_gpu(train_loader, valid_loader, stats,  resume_from_checkpoint=None):
    # 2. Initialize Accelerator
    # This should be one of the first lines in your script.
    accelerator = Accelerator()

    print(f"Accelerate distributed-training status:")
    print(f" - Distributed training mode: {accelerator.distributed_type}")
    print(f" - Total processes (GPU count): {accelerator.num_processes}")
    print(f" - Current process index: {accelerator.process_index}")
    print(f" - Current device: {accelerator.device}")
    print("-" * 30)

    # 3. Accelerator will handle device placement.
    # No need for manual device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = accelerator.device

    num_epochs = 300

    # Instantiate your model, optimizer, and scheduler as usual
    # BUT without any .to(device) calls.
    model = HybridRadiationModel(device, dropout_rate = 0.1) 
    loss_fn = WeightedMSEWithAlbedoPenalty()
    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay = 1e-5)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=100, T_mult=1)
    # scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

    stats_on_device = {
        'planar': torch.tensor(np.array(stats['planar']), device=device, dtype=torch.float32),
        'targets': torch.tensor(np.array(stats['targets']), device=device, dtype=torch.float32)
        # Convert any additional keys as well
    }

    tracker = TrainingTracker()
    accelerator.register_for_checkpointing(tracker)

    model, optimizer, scheduler, train_loader, valid_loader = accelerator.prepare(
        model, optimizer, scheduler, train_loader, valid_loader
    )

    path_CHECKPOINT = path_model+"training_checkpoint/"

    if os.path.exists(path_CHECKPOINT):
        accelerator.print(f"Resuming from checkpoint '{path_CHECKPOINT}' ...")
        # accelerator.load_state automatically restores the model, optimizer, scheduler, and registered tracker
        accelerator.load_state(path_CHECKPOINT)
        accelerator.print(f"Continuing from epoch {tracker.epoch} ")

    # --- Training setup ---
    train_loss_history = []
    valid_loss_history = []
    path_true_csv = path_validation+'model_valid_true.csv'
    path_valid_csv = path_validation+'model_valid_predict.csv'


    
    
    # 5. Use accelerator.is_main_process to control actions like file I/O
    if accelerator.is_main_process:
        true_sum = pd.DataFrame(data=None, columns=['SW_flux', 'LW_flux'])
        true_sum.to_csv(path_true_csv, header=True, index=False)
        pred_sum = pd.DataFrame(data=None, columns=['SW_flux', 'LW_flux'])
        pred_sum.to_csv(path_valid_csv, header=True, index=False)

    for epoch in range(tracker.epoch, num_epochs):
        train_loss_sum = torch.tensor(0.0, device=device)
        train_samples_count = torch.tensor(0, device=device)
        all_train_preds_sw, all_train_preds_lw = [], []
        all_train_targets_sw, all_train_targets_lw = [], []
        model.train()
        for i, batch in enumerate(train_loader):
            if not is_valid_batch(batch):
                if accelerator.is_main_process:
                    print(f"Epoch {epoch+1}, Batch {i+1}: Skipping invalid batch")
                continue
            
            # Manually move tensors created in the loop to the correct device
            ori_batch_planar = batch["planar"] * stats_on_device['planar'][1] + stats_on_device['planar'][0]
            sst_k = (ori_batch_planar[:, 5] + 273.15).to(device)
            Solar = ori_batch_planar[:, 10].to(device)

            ori_SZA = ori_batch_planar[:, 2].to(device)
            cos_SZA = (torch.cos(ori_SZA*np.pi/180) - 0.7852452) / 0.14707759
            enhanced_planar = torch.cat([ori_SZA.unsqueeze(1), batch["planar"][:, 5:7], batch["planar"][:, 8:], cos_SZA.unsqueeze(1)], dim=1) 
            # Skip longitude, latitude, RZA, VZA, and Clear Fraction

            batch["planar"] = enhanced_planar
            
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                outputs = model(
                    era5_data=batch["era5_vertical"],
                    merra2_data=batch["merra2_vertical"],
                    planar_feats=batch["planar"],
                    sst_k=sst_k
                )
                output_sw = outputs[0].flatten()
                output_lw = outputs[1].flatten()
                output_lw = (output_lw - stats_on_device['targets'][0][1]) / stats_on_device['targets'][1][1]  # Normalize LW output

                target_sw = batch["targets"][:, 0].flatten()
                target_lw = batch["targets"][:, 1].flatten()

                total_loss, loss_sw, loss_lw, physical_penalty_loss, loss_albedo, loss_flux_weighted = loss_fn(output_sw, target_sw, output_lw, target_lw, Solar, stats_on_device)

                # 6. Use accelerator.backward() instead of loss.backward()
                accelerator.backward(total_loss)
                optimizer.step()
            
            # Note: Loss aggregation for logging can be tricky. 
            # This value is local to each process.
            train_loss_sum += total_loss.detach() * batch_size
            train_samples_count += batch_size

            # Use detach() to avoid storing unnecessary gradient information and save memory
            all_train_preds_sw.append(output_sw.detach())
            all_train_preds_lw.append(output_lw.detach())
            all_train_targets_sw.append(target_sw.detach())
            all_train_targets_lw.append(target_lw.detach())

        train_loss_sum = accelerator.reduce(train_loss_sum, reduction="sum")
        train_samples_count = accelerator.reduce(train_samples_count, reduction="sum")
        
        # Compute the mean training loss
        avg_train_loss = train_loss_sum / train_samples_count

        all_train_preds_sw_gathered = accelerator.gather(torch.cat(all_train_preds_sw))
        all_train_preds_lw_gathered = accelerator.gather(torch.cat(all_train_preds_lw))
        all_train_targets_sw_gathered = accelerator.gather(torch.cat(all_train_targets_sw))
        all_train_targets_lw_gathered = accelerator.gather(torch.cat(all_train_targets_lw))


        # --- Validation Loop ---
        model.eval()
        all_valid_preds_sw, all_valid_preds_lw = [], []
        all_valid_targets_sw, all_valid_targets_lw = [], []

        valid_loss_sum = torch.tensor(0.0, device=device)
        valid_samples_count = torch.tensor(0, device=device)
        
        with torch.no_grad():
            for i, batch in enumerate(valid_loader):
                ori_batch_planar = batch["planar"] * stats_on_device['planar'][1] + stats_on_device['planar'][0]
                sst_k = (ori_batch_planar[:, 5] + 273.15).to(device)
                Solar = ori_batch_planar[:, 10].to(device) # Needed for loss calculation

                ori_SZA = ori_batch_planar[:, 2].to(device)
                cos_SZA = (torch.cos(ori_SZA*np.pi/180) - 0.7852452) / 0.14707759
                enhanced_planar = torch.cat([ori_SZA.unsqueeze(1), batch["planar"][:, 5:7], batch["planar"][:, 8:], cos_SZA.unsqueeze(1)], dim=1) 
                # Skip longitude, latitude, RZA, VZA, and Clear Fraction
                batch["planar"] = enhanced_planar
                
                outputs = model(
                    era5_data=batch["era5_vertical"],
                    merra2_data=batch["merra2_vertical"],
                    planar_feats=batch["planar"],
                    sst_k=sst_k
                )
                output_sw_valid = outputs[0].flatten()
                output_lw_valid = outputs[1].flatten()
                output_lw_valid = (output_lw_valid - stats_on_device['targets'][0][1]) / stats_on_device['targets'][1][1]  # Normalize LW output

                target_sw_valid = batch["targets"][:, 0].flatten()
                target_lw_valid = batch["targets"][:, 1].flatten()

                valid_total_loss, valid_loss_sw, valid_loss_lw, valid_physical_penalty_loss, valid_loss_albedo, valid_loss_flux_weighted = loss_fn(output_sw_valid, target_sw_valid, output_lw_valid, target_lw_valid, Solar, stats_on_device)
                valid_loss_sum += valid_total_loss.detach() * batch_size
                valid_samples_count += batch_size
                
                all_valid_preds_sw.append(output_sw_valid)
                all_valid_preds_lw.append(output_lw_valid)
                all_valid_targets_sw.append(target_sw_valid)
                all_valid_targets_lw.append(target_lw_valid)

                if accelerator.is_main_process and i % 3000 == 0:
                    sw_val = valid_loss_sw.item()
                    lw_val = valid_loss_lw.item()
                    phys_val = valid_physical_penalty_loss.item()
                    alb_val = valid_loss_albedo.item()
                    flux_w_val = valid_loss_flux_weighted.item()
                    total_val = valid_total_loss.item()
                    
                    # Compute the contribution of each loss term to the total loss
                    def calc_percent(val):
                        return f"({val/total_val*100:.1f}%)"
                    
                    loss_report = (
                        f"Epoch {epoch+1} | Batch {i} Loss Composition:\n"
                        f"  {'Shortwave Flux MSE:':<30} {sw_val:.4f} {calc_percent(sw_val)}\n"
                        f"  {'Longwave Flux MSE:':<30} {lw_val:.4f} {calc_percent(lw_val)}\n"
                        f"  {'Physical Constraint Penalty:':<30} {phys_val:.4f} {calc_percent(phys_val)}\n"
                        f"  {'Albedo MSE:':<30} {alb_val:.4f} {calc_percent(alb_val)}\n"
                        f"  {'Flux-Weighted Albedo Error:':<30} {flux_w_val:.4f} {calc_percent(flux_w_val)}\n"
                        f"{'-'*50}\n"
                        f"  {'TOTAL LOSS:':<30} {total_val:.4f}"
                    )
                    
                    print(loss_report)

        valid_loss_sum = accelerator.reduce(valid_loss_sum, reduction="sum")
        valid_samples_count = accelerator.reduce(valid_samples_count, reduction="sum")
        avg_valid_loss = valid_loss_sum / valid_samples_count

        # 7. Use accelerator.gather() to collect results from all processes
        all_valid_preds_sw_gathered = accelerator.gather(torch.cat(all_valid_preds_sw))
        all_valid_preds_lw_gathered = accelerator.gather(torch.cat(all_valid_preds_lw))
        all_valid_targets_sw_gathered = accelerator.gather(torch.cat(all_valid_targets_sw))
        all_valid_targets_lw_gathered = accelerator.gather(torch.cat(all_valid_targets_lw))
        
        # Solar for the entire validation set (assuming it's accessible, might need adjustment)
        # For simplicity, we recalculate loss on the gathered data on the main process.
        # This requires gathering sw_in for the validation set as well.
        # A simpler approach for now is to just calculate R2.
        
        # 8. All metric calculations and logging happen only on the main process
        if accelerator.is_main_process:
            # --- Compute training-set R2 ---
            y_true_sw_train = all_train_targets_sw_gathered.cpu().numpy()
            y_pred_sw_train = all_train_preds_sw_gathered.cpu().numpy()
            y_true_lw_train = all_train_targets_lw_gathered.cpu().numpy()
            y_pred_lw_train = all_train_preds_lw_gathered.cpu().numpy()
            
            r2_SW_train = r2_score(y_true_sw_train, y_pred_sw_train)
            r2_LW_train = r2_score(y_true_lw_train, y_pred_lw_train)

            # --- Compute validation-set R2 ---
            y_true_sw_valid = all_valid_targets_sw_gathered.cpu().numpy()
            y_pred_sw_valid = all_valid_preds_sw_gathered.cpu().numpy()
            y_true_lw_valid = all_valid_targets_lw_gathered.cpu().numpy()
            y_pred_lw_valid = all_valid_preds_lw_gathered.cpu().numpy()

            r2_SW_valid = r2_score(y_true_sw_valid, y_pred_sw_valid)
            r2_LW_valid = r2_score(y_true_lw_valid, y_pred_lw_valid)
            
            # --- Update the logging output ---
            print(f"Epoch {epoch+1}/{num_epochs} | "
                f"Train Loss: {avg_train_loss.item():.4f} | "
                f"Train R2 SW: {r2_SW_train:.4f}, LW: {r2_LW_train:.4f} | "
                f"Valid Loss: {avg_valid_loss.item():.4f} | "
                f"Valid R2 SW: {r2_SW_valid:.4f}, LW: {r2_LW_valid:.4f}")

            
            targets_mean_np = stats_on_device['targets'][0].cpu().numpy()
            targets_std_np = stats_on_device['targets'][1].cpu().numpy()

            # --- Saving Logic (only on main process) ---
            if epoch == num_epochs - 1:
                true_data = np.vstack([y_true_sw_valid, y_true_lw_valid]).T * targets_std_np + targets_mean_np
                pred_data = np.vstack([y_pred_sw_valid, y_pred_lw_valid]).T * targets_std_np + targets_mean_np
                
                true_sum = pd.DataFrame(data=true_data, columns=['SW_flux', 'LW_flux'])
                true_sum.to_csv(path_true_csv, header=False, index=False, mode='a')
                pred_sum = pd.DataFrame(data=pred_data, columns=['SW_flux', 'LW_flux'])
                pred_sum.to_csv(path_valid_csv, header=False, index=False, mode='a')
            
            print(f"Saving checkpoint for epoch {epoch+1}...")

            # torch.save(accelerator.get_state_dict(model), Path(path_model) / f"model_epoch_{epoch+1}.pth")
            accelerator.save(
                            accelerator.get_state_dict(model),
                            Path(path_model) / f"model_epoch_{epoch+1}.pth"
                            )
        
            # 9. Unwrap the model before saving the state_dict
            # unwrapped_model = accelerator.unwrap_model(model)
            # torch.save({
            #     'epoch': epoch,
            #     'model_state_dict': accelerator.get_state_dict(model),
            #     'optimizer_state_dict': accelerator.get_state_dict(optimizer),
            #     'scheduler_state_dict': accelerator.get_state_dict(scheduler),
            # }, path_CHECKPOINT)
            tracker.epoch = epoch + 1 

            accelerator.save_state(output_dir=path_CHECKPOINT)

        scheduler.step()

if __name__ == '__main__':
    # Check whether a checkpoint is available for resuming
    checkpoint_path = path_model + "training_checkpoint/"
    resume_training = os.path.exists(checkpoint_path)
    
    train_multi_gpu(train_loader, valid_loader, stats, 
                   resume_from_checkpoint=checkpoint_path if resume_training else None)
    # train_multi_gpu(train_loader, valid_loader, stats)
