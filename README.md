# Wuji Hand Retargeting

Retarget [MANO](https://mano.is.tue.mpg.de/) hand poses to [Wuji](https://github.com/benthebear93/wuji_hand) dexterous hand joint angles using [dex-retargeting](https://github.com/dexsuite/dex-retargeting).

## Features

- **MANO forward kinematics** — pure NumPy implementation (no PyTorch/SMPLX dependency)
- **Automatic frame alignment** — Procrustes alignment from MANO canonical frame to Wuji frame
- **Multiple input formats** — axis-angle parameters, rotation matrices (VITRA3D), or 21-joint positions (OpenPose order)
- **Multiple retargeting strategies** — DexPilot (default), position-based, and vector-based configs included

## Installation

```bash
pip install -e .
```

**Dependencies:**
- `numpy`
- [`dex_retargeting`](https://github.com/dexsuite/dex-retargeting)

**MANO model data** (not included — requires registration):
Download `MANO_RIGHT_clean.npz` / `MANO_LEFT_clean.npz` from [https://mano.is.tue.mpg.de/](https://mano.is.tue.mpg.de/)

## Quick Start

```python
from wuji_retargeting import ManoToWujiRetargeter

retargeter = ManoToWujiRetargeter(
    side="right",
    mano_data_path="/path/to/MANO_RIGHT_clean.npz",
)

# From 21-joint positions (OpenPose order)
wuji_angles = retargeter.retarget_from_joint_positions(joints_21x3, global_orient_3x3)

# From MANO rotation matrices (VITRA3D format)
wuji_angles = retargeter.retarget_from_mano_rotmats(hand_pose_15x3x3, global_orient_3x3)

# From MANO axis-angle parameters
wuji_angles = retargeter.retarget_from_mano_params(hand_pose_45, global_orient_3)
```

## Repo Structure

```
wuji-hand-retargeting/
├── wuji_retargeting/       # Core Python package
│   ├── __init__.py
│   └── mano_to_wuji.py    # Retargeter + MANO FK
├── config/                 # dex-retargeting YAML configs
│   ├── wuji_hand_right_dexpilot.yml   (default)
│   ├── wuji_hand_right.yml            (position-based)
│   ├── wuji_hand_right_vector.yml     (vector-based)
│   ├── wuji_hand_right_no_freejoint.yml
│   └── wuji_hand_left.yml
├── assets/wuji_hand/       # Robot description
│   ├── urdf/               # URDF files (right, left, ROS variants)
│   └── meshes/             # STL meshes
├── examples/               # Demo scripts
│   └── vitra3d_wuji_comparison.py
└── setup.py
```

## Retargeting Pipeline

1. **MANO FK**: Axis-angle or rotation matrix params → 21 joint positions (OpenPose order)
2. **Frame alignment**: World-space joints → wrist-relative → undo global orient → Procrustes align → scale to Wuji hand size
3. **dex-retargeting**: Aligned joint positions/vectors → DexPilot optimizer → Wuji joint angles (20 DOF)

## Retargeting Configs

| Config | Method | Description |
|--------|--------|-------------|
| `wuji_hand_right_dexpilot.yml` | DexPilot | Default. Matches fingertip directions from wrist. Best overall quality. |
| `wuji_hand_right.yml` | Position | Matches absolute fingertip + mid-finger positions. Uses free joint. |
| `wuji_hand_right_vector.yml` | Vector | Matches wrist→fingertip direction vectors. |
| `wuji_hand_right_no_freejoint.yml` | Position | Position-based without free joint DOF. |

## Finger Mapping

| MANO (OpenPose) | Wuji |
|-----------------|------|
| Thumb (joints 1-4) | finger1 (joints 1-4) |
| Index (joints 5-8) | finger2 (joints 1-4) |
| Middle (joints 9-12) | finger3 (joints 1-4) |
| Ring (joints 13-16) | finger4 (joints 1-4) |
| Pinky (joints 17-20) | finger5 (joints 1-4) |
