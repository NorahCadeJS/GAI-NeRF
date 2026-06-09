#!/bin/bash
# Canonical launch commands for GAI-NeRF (BLE / MIMO / RFID).
# Use the `--` separator so torchrun does not swallow the script's --m flag.
set -e

# ----------------------------------------------------------------------
# RFID spatial-spectrum prediction
# ----------------------------------------------------------------------
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 nerf2_run_ddp.py -- \
  --config configs/rfid-spectrum.yml --mode train --dataset_type rfid --m pga

# ----------------------------------------------------------------------
# BLE RSSI prediction
# ----------------------------------------------------------------------
# CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 nerf2_run_ddp.py -- \
#   --config configs/ble-rssi_wop2.yml --mode train --dataset_type ble --m pga

# ----------------------------------------------------------------------
# MIMO CSI prediction
# ----------------------------------------------------------------------
# CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 nerf2_run_ddp.py -- \
#   --config configs/mimo-csi2.yml --mode train --dataset_type mimo --m pga

# ----------------------------------------------------------------------
# Single-GPU equivalents (standalone runners)
# ----------------------------------------------------------------------
# python nerf2_run_rfid_wop.py --config configs/rfid-spectrum.yml --mode train --m pga
# python nerf2_run_ble_wop.py  --config configs/ble-rssi_wop2.yml --mode train --m pga
# python nerf2_run_csi_wop.py  --config configs/mimo-csi2.yml     --mode train --m pga
