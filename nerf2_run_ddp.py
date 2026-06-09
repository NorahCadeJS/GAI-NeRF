# -*- coding: utf-8 -*-
"""
Unified Distributed Data Parallel (DDP) training script
Supports both BLE RSSI and MIMO CSI datasets
"""

import os
import argparse
import yaml
import datetime
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

# Enable detailed distributed debugging
os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
os.environ["NCCL_DEBUG"] = "INFO"
os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"

# Default configuration mapping
DEFAULT_CONFIGS = {
    'ble': 'configs/ble-rssi_wop2.yml',
    'mimo': 'configs/mimo-csi2.yml',
    'rfid': 'configs/rfid-spectrum.yml',
}

# Default training parameters
DEFAULT_PARAMS = {
    ('ble', 'pga'): {"lr": 8e-4, "wd": 1e-6, "em": 8e-7, 'T_0': 2500},
    ('ble', 'pgap'): {"lr": 8e-4, "wd": 1e-6, "em": 8e-7, 'T_0': 2500},
    ('ble', 'other'): {"lr": 8e-5, "wd": 8e-6, "em": 8e-6, 'T_0': 800},
    ('mimo', 'pga'): {"lr": 5e-4, "wd": 1e-6, "em": 1e-7, 'T_0': 3000},
    ('mimo', 'pgap'): {"lr": 5e-4, "wd": 1e-6, "em": 1e-7, 'T_0': 3000},
    ('mimo', 'other'): {"lr": 1e-4, "wd": 1e-5, "em": 1e-5, 'T_0': 1000},
    ('rfid', 'pga'):  {"lr": 2e-4, "wd": 5e-5, "em": 1e-6, 'T_0': 10000},
    ('rfid', 'pgap'): {"lr": 2e-4, "wd": 5e-5, "em": 1e-6, 'T_0': 10000},
    ('rfid', 'other'):{"lr": 2e-4, "wd": 5e-5, "em": 1e-6, 'T_0': 10000},
}


def setup_ddp(rank, world_size):
    """Initialize DDP with error handling and communication test"""
    try:
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            world_size=world_size,
            rank=rank,
            timeout=datetime.timedelta(seconds=3600)
        )
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        print(f"[Rank {rank}] DDP initialized on device {os.environ['LOCAL_RANK']}")
        
        # Test communication
        tensor = torch.randn(10, device=f'cuda:{rank}')
        dist.all_reduce(tensor)
        print(f"[Rank {rank}] Communication test passed")
        
    except Exception as e:
        print(f"[Rank {rank}] DDP setup failed: {e}")
        raise


def get_runner_class(dataset_type):
    """
    Dynamically import the corresponding NeRF2_Runner class based on dataset type
    
    Args:
        dataset_type: Dataset type ('ble', 'mimo', 'rfid', etc.)
    
    Returns:
        NeRF2_Runner class
    """
    dataset_type = dataset_type.lower()
    
    if dataset_type == 'ble':
        from nerf2_run_ble_wop import NeRF2_Runner  # noqa: F401
        return NeRF2_Runner
    elif dataset_type == 'mimo':
        from nerf2_run_csi_wop import NeRF2_Runner  # noqa: F401
        return NeRF2_Runner
    elif dataset_type == 'rfid':
        from nerf2_run_rfid_wop import NeRF2_Runner  # noqa: F401
        return NeRF2_Runner
    else:
        # Default to CSI runner, fallback to BLE if import fails
        try:
            from nerf2_run_csi_wop import NeRF2_Runner  # noqa: F401
            return NeRF2_Runner
        except ImportError:
            from nerf2_run_ble_wop import NeRF2_Runner  # noqa: F401
            return NeRF2_Runner


def get_default_params(dataset_type, model_type):
    """
    Get default training parameters based on dataset and model type
    
    Args:
        dataset_type: Dataset type ('ble', 'mimo')
        model_type: Model type ('pga', 'pgap', etc.)
    
    Returns:
        dict: Dictionary containing training parameters
    """
    dataset_type = dataset_type.lower()
    model_key = model_type if model_type in ('pga', 'pgap') else 'other'
    key = (dataset_type, model_key)
    
    # Try specific key, then fallback to 'other' for the dataset, then default
    return DEFAULT_PARAMS.get(key) or DEFAULT_PARAMS.get((dataset_type, 'other')) or \
           {"lr": 1e-4, "wd": 1e-5, "em": 1e-5, 'T_0': 1000}


def get_default_config(dataset_type):
    """
    Get default config file path based on dataset type
    
    Args:
        dataset_type: Dataset type ('ble', 'mimo')
    
    Returns:
        str: Default config file path
    """
    return DEFAULT_CONFIGS.get(dataset_type.lower(), DEFAULT_CONFIGS['ble'])


def create_data_loaders(worker, rank, world_size, dataset_type):
    """
    Create DataLoader instances with DDP samplers
    
    Args:
        worker: NeRF2_Runner instance
        rank: Process rank
        world_size: Total number of processes
        dataset_type: Dataset type for configuration
    
    Returns:
        tuple: (train_loader, test_loader)
    """
    dataset_type = dataset_type.lower()
    is_ble = (dataset_type == 'ble')
    
    # Create distributed samplers
    train_sampler = DistributedSampler(
        worker.train_set,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True
    )
    test_sampler = DistributedSampler(
        worker.test_set,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        drop_last=False
    )
    
    # Configure DataLoader parameters
    num_workers = 2 if is_ble else 0
    loader_kwargs = {
        'batch_size': worker.batch_size,
        'num_workers': num_workers,
        'pin_memory': not is_ble,
        'persistent_workers': (num_workers > 0),
    }
    if num_workers > 0:
        loader_kwargs['prefetch_factor'] = 2
    
    train_loader = DataLoader(worker.train_set, sampler=train_sampler, **loader_kwargs)
    test_loader = DataLoader(worker.test_set, sampler=test_sampler, **loader_kwargs)
    
    return train_loader, test_loader


def main_worker(rank, world_size, args, kwargs):
    """Main worker process function"""
    setup_ddp(rank, world_size)
    local_rank = int(os.environ['LOCAL_RANK'])
    dataset_type = args.dataset_type.lower()

    # Get training parameters
    params = get_default_params(dataset_type, args.m)

    # Dynamically import and instantiate Runner
    NeRF2_Runner = get_runner_class(dataset_type)

    # Prepare runner arguments
    runner_kwargs = {
        'mode': args.mode,
        'dataset_type': args.dataset_type,
        'params': params,
        'm': args.m,
        'n': args.n,
        'id': args.id,
        **kwargs
    }
    
    # Add checkpoint parameters for BLE runner
    if dataset_type == 'ble':
        runner_kwargs.update({
            'checkpoint_lr': None,
            'checkpoint_wd': None,
            'checkpoint_T0': None,
            'checkpoint_eta_min': None
        })
    
    worker = NeRF2_Runner(**runner_kwargs)

    # Setup DDP wrapper
    worker.devices = torch.device(f'cuda:{local_rank}')
    worker.nerf2_network = DistributedDataParallel(
        worker.nerf2_network.to(local_rank),
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=True,
        gradient_as_bucket_view=True,
        broadcast_buffers=True,
        bucket_cap_mb=25,
    )

    # Create data loaders
    worker.train_iter, worker.test_iter = create_data_loaders(
        worker, rank, world_size, dataset_type
    )

    # Set distributed training attributes
    worker.rank = rank
    worker.world_size = world_size
    worker.is_distributed = True

    # Print training info (only on rank 0)
    if rank == 0:
        print(f"[DDP] Training on {world_size} GPUs...")
        print(f"[DDP] Dataset type: {args.dataset_type}")
        print(f"[DDP] Model type: {args.m}")
        print(f"[DDP] Batch size per GPU: {worker.batch_size}")
        print(f"[DDP] Total effective batch size: {worker.batch_size * world_size}")

    # Train or evaluate
    try:
        if args.mode == 'test':
            if rank == 0:
                if dataset_type == 'rfid':
                    res = worker.eval_network_spectrum()
                elif dataset_type == 'ble':
                    res = worker.eval_network_rssi()
                else:  # mimo / csi
                    res = worker.eval_network_csi()
                print(f"[DDP] Test result = {res}")
        else:
            worker.train()
    except Exception as e:
        print(f"[Rank {rank}] {args.mode} failed: {e}")
        raise
    finally:
        dist.destroy_process_group()


def run_ddp():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='NeRF2 Distributed Data Parallel Training')
    parser.add_argument('--config', type=str, default=None, help='Config file path')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'], 
                       help='Train or test mode')
    parser.add_argument('--dataset_type', type=str, default='ble', choices=['ble', 'mimo', 'rfid'], 
                       help='Dataset type: ble for RSSI, mimo for CSI')
    parser.add_argument('--m', type=str, default='pga', help='Model type')
    parser.add_argument('--n', type=str, default='optuna', help='Optimizer type')
    parser.add_argument('--id', type=int, default=1, help='Experiment ID')
    args = parser.parse_args()

    # Use default config if not specified
    if args.config is None:
        args.config = get_default_config(args.dataset_type)
        print(f"[INFO] Using default config: {args.config}")

    # Load config file
    with open(args.config) as f:
        kwargs = yaml.safe_load(f)

    # Get distributed training parameters from environment
    rank = int(os.environ['RANK'])
    world_size = int(os.environ['WORLD_SIZE'])

    # Start main worker process
    main_worker(rank, world_size, args, kwargs)


if __name__ == '__main__':
    run_ddp()

