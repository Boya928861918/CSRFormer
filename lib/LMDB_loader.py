import lmdb
import pickle
import msgpack
import msgpack_numpy
import os
from tqdm import tqdm
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

def worker_init_fn(worker_id):
    """
    Apply the msgpack-numpy patch when each DataLoader worker starts.
    This is essential for correct decoding in a multiprocessing environment.
    """
    msgpack_numpy.patch()

class LMDBRadiationDataset():
    """LMDB-based radiation dataset"""
    
    def __init__(self, lmdb_path, transform=None):
        self.lmdb_path = lmdb_path
        self.transform = transform
        # __init__ now only reads metadata to determine dataset length
        # It opens the environment temporarily and closes it immediately without storing the handle as an instance attribute

        try:
            self.valid_indices = []
            
            # Temporarily open the environment to get the total sample count
            with lmdb.open(self.lmdb_path, readonly=True, lock=False) as env:
                with env.begin(write=False) as txn:
                    metadata_bytes = txn.get(b'__metadata__')
                    self.metadata = msgpack.loads(metadata_bytes, raw=False)
                    self.total_samples = self.metadata['total_samples']

                    self.valid_indices = list(range(self.total_samples))
        except lmdb.Error as e:
            raise IOError(f"Unable to open or read LMDB file: {self.lmdb_path}") from e
            
        print(f"Filtering complete, found {len(self.valid_indices)} valid samples.")

        self.env = None

    
    def __len__(self):
        return len(self.valid_indices)
    
    def __getitem__(self, idx):
        # Key change: lazily initialize a separate env for each worker
        if self.env is None:
            # When a worker calls __getitem__ for the first time, it creates its own persistent database connection
            self.env = lmdb.open(self.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)

        original_idx = self.valid_indices[idx]
        key = str(original_idx).encode()

        with self.env.begin(write=False) as txn:
            serialized_value = txn.get(key)
            if serialized_value is None:
                raise IndexError(f"Valid index {idx} (original index {original_idx}) does not exist in the LMDB database.")
            
            value = msgpack.loads(serialized_value, object_hook=msgpack_numpy.decode, raw=False, strict_map_key=False)

            def reconstruct_array(key):
                dtype = np.dtype(value['dtypes'][key])
                shape = tuple(value['shapes'][key])
                return np.frombuffer(value[key], dtype=dtype).reshape(shape).copy()
            
            planar = torch.from_numpy(reconstruct_array('planar'))
            era5 = torch.from_numpy(reconstruct_array('era5'))
            merra2 = torch.from_numpy(reconstruct_array('merra2'))
            targets = torch.from_numpy(reconstruct_array('targets'))

            sample = {
                'planar': planar,
                'era5_vertical': era5,
                'merra2_vertical': merra2,
                'targets': targets
            }
            
            if self.transform:
                sample = self.transform(sample)
                
            return sample
    
    def close(self):
        """Close the LMDB environment"""
        self.env.close()

def create_lmdb_dataloader(lmdb_path, batch_size=32, num_workers=4, shuffle=True, transform=None):
    """Create a data loader backed by LMDB"""
    # Create the dataset
    dataset = LMDBRadiationDataset(lmdb_path, transform=transform)
    
    # Create the data loader
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True, 
        worker_init_fn=worker_init_fn
    )

class NormalizationTransform:
    """Apply dataset normalization transform"""
    
    def __init__(self, stats):
        """
        Args:
            stats: dictionary containing the statistics for each feature
        """
        self.stats = stats
        
        # Convert to tensors to enable GPU acceleration
        self.planar_mean = torch.tensor(stats['planar'][0], dtype=torch.float32)
        self.planar_std = torch.tensor(stats['planar'][1], dtype=torch.float32)
        
        self.era5_mean = torch.tensor(stats['era5'][0], dtype=torch.float32)
        self.era5_std = torch.tensor(stats['era5'][1], dtype=torch.float32)
        
        self.merra2_mean = torch.tensor(stats['merra2'][0], dtype=torch.float32)
        self.merra2_std = torch.tensor(stats['merra2'][1], dtype=torch.float32)
    
    def __call__(self, sample):
        """Apply normalization transform"""
        # Normalize planar features
        sample['planar'] = (sample['planar'] - self.planar_mean) / self.planar_std
        
        # Normalize ERA5 vertical data
        era5 = sample['era5_vertical']
        era5_normalized = (era5 - self.era5_mean) / self.era5_std
        sample['era5_vertical'] = era5_normalized
        
        # Normalize MERRA-2 vertical data
        merra2 = sample['merra2_vertical']
        merra2_normalized = (merra2 - self.merra2_mean) / self.merra2_std
        sample['merra2_vertical'] = merra2_normalized
        
        return sample
