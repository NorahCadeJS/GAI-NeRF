# GAI-NeRF: A Geometric Algebra-Informed NeRF Framework for Generalizable Wireless Channel Prediction

GAI-NeRF extends the neural radio-frequency radiance field (NeRF²) idea with a
**geometric-algebra-informed** attention backbone. Rays, transmitter positions
and sample points are embedded as projective-geometric-algebra (PGA)
multivectors and processed by a GATr-based equivariant encoder that produces a
global **CLS token**; the token conditions a ResRePU/MLP field network whose
outputs are integrated by a learned ray-tracing head. The same model supports
three wireless prediction tasks:

| Task | dataset_type | renderer mode | target |
|------|--------------|---------------|--------|
| RFID spatial spectrum | `rfid` | `spectrum` | 90×360 angular spectrum |
| BLE RSSI              | `ble`  | `rssi`    | per-gateway RSSI |
| MIMO CSI (5G)         | `mimo` | `csi`     | downlink CSI (26 subcarriers) |

## Repository layout

```text
GAI-Nerf/
├── nerf2_run_ddp.py          # unified launcher (single-/multi-GPU DDP), routes by --dataset_type
├── nerf2_run_rfid_wop.py     # RFID  runner (train / eval_network_spectrum)
├── nerf2_run_ble_wop.py      # BLE   runner (train / eval_network_rssi)
├── nerf2_run_csi_wop.py      # MIMO  runner (train / eval_network_csi)
├── model_new.py              # NeRF2 network + GATr CLS encoder + ray-tracing head
├── renderer.py               # spectrum / RSSI / CSI volume renderers
├── dataloader.py             # Spectrum / BLE / CSI datasets
├── pos_enc.py                # positional encodings
├── powermlp.py               # ResRePU blocks
├── utils.py, utils_file/     # helpers, logger, painter
├── gatr/                     # geometric-algebra transformer library
├── dataset_tools/            # gen_spectrum.py (Bartlett spatial-spectrum generator)
└── configs/                  # rfid-spectrum.yml, ble-rssi_wop2.yml, mimo-csi2.yml, rfid-spectrum-mlp.yml
```

## Environment

```bash
conda env create -f conda_env.yml      # or: pip install -r requirements.txt
conda activate nerf2
```

Key dependencies: PyTorch, `gatr`, `performer-pytorch`, `nerfacc`, `clifford`,
`scikit-image`, `tensorboardX`, `einops`.

## Data

Place each dataset under `data/<TASK>/...` and point `path.datadir` in the
matching config to it (e.g. `data/RFID/s23/`). Datasets are not shipped with the
code. `train_index.txt` / `test_index.txt` are generated automatically on first
run if absent.

## Training

Single GPU (standalone runners):

```bash
python nerf2_run_rfid_wop.py --config configs/rfid-spectrum.yml --mode train --m pga
python nerf2_run_ble_wop.py  --config configs/ble-rssi_wop2.yml --mode train --m pga
python nerf2_run_csi_wop.py  --config configs/mimo-csi2.yml     --mode train --m pga
```

Multi-GPU (DistributedDataParallel via the unified launcher; note the `--`
separator so `torchrun` does not swallow `--m`):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 nerf2_run_ddp.py -- \
    --config configs/rfid-spectrum.yml --mode train --dataset_type rfid --m pga
```

`--m` selects the field backbone: `pga` (default, ResRePU). Setting
`pga_backbone: mlp` in a config switches the field network to plain
Linear+LayerNorm+LeakyReLU blocks (used for the RFID ablation).

## Evaluation

```bash
python nerf2_run_rfid_wop.py --config configs/rfid-spectrum.yml --mode test --m pga   # median SSIM
python nerf2_run_ble_wop.py  --config configs/ble-rssi_wop2.yml --mode test --m pga   # median RSSI error
python nerf2_run_csi_wop.py  --config configs/mimo-csi2.yml     --mode test --m pga   # median SNR
```

`ddp.sh` collects the canonical launch commands for all three tasks.

## Implementation notes

- The ray-tracing head's softmax temperature/scale are floored away from zero;
  without this, weight decay drives their product to ~0 and the division's
  backward overflows to NaN gradients late in training.
- The model's `n_samples` is kept in sync with the renderer's so the
  ray-tracing reshape stays consistent across tasks.
