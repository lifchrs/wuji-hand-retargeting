"""MANO hand pose → Wuji hand joint angle retargeting.

Converts MANO hand poses (from VITRA3D, WiLoR, or any MANO-compatible source)
into Wuji hand joint angles using the dex-retargeting optimization framework.

Supported input methods:
    1. MANO pose parameters (axis-angle or rotation matrices) → FK → retarget
    2. Pre-computed 21-joint positions (OpenPose order) → retarget
    3. WiLoR / VITRA3D joint positions → retarget

Example:
    retargeter = ManoToWujiRetargeter(side="right")

    # From pre-computed joint positions (VITRA3D joints_worldspace)
    wuji_angles = retargeter.retarget_from_joint_positions(joints_21x3)

    # From MANO rotation matrices (VITRA3D hand_pose format)
    wuji_angles = retargeter.retarget_from_mano_rotmats(hand_pose_15x3x3, global_orient_3x3)

    # From MANO axis-angle params
    wuji_angles = retargeter.retarget_from_mano_params(hand_pose_45, global_orient_3)
"""

import numpy as np
from pathlib import Path
from typing import Optional

# MANO joint reordering: internal MANO (16 base + 5 tips) → OpenPose convention
MANO_TO_OPENPOSE = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]

# Vertex IDs for fingertip joints (from smplx.vertex_ids['mano'])
MANO_TIP_VERTEX_IDS = {
    "thumb": 744,
    "index": 320,
    "middle": 443,
    "ring": 555,
    "pinky": 672,
}

# Default paths (relative to this package's repo root)
_PACKAGE_ROOT = Path(__file__).parent
_REPO_ROOT = _PACKAGE_ROOT.parent
_RETARGET_CFG_DIR = _REPO_ROOT / "config"
_WUJI_URDF_DIR = _REPO_ROOT / "assets" / "wuji_hand" / "urdf"


def rodrigues(rotvec: np.ndarray) -> np.ndarray:
    """Convert axis-angle rotation vector(s) to rotation matrix/matrices.

    Args:
        rotvec: (..., 3) axis-angle vectors.

    Returns:
        (..., 3, 3) rotation matrices.
    """
    shape = rotvec.shape[:-1]
    rotvec = rotvec.reshape(-1, 3)
    theta = np.linalg.norm(rotvec, axis=1, keepdims=True)  # (N, 1)
    theta = np.clip(theta, 1e-8, None)
    k = rotvec / theta  # normalized axis (N, 3)

    # Skew-symmetric matrix
    K = np.zeros((len(k), 3, 3))
    K[:, 0, 1] = -k[:, 2]
    K[:, 0, 2] = k[:, 1]
    K[:, 1, 0] = k[:, 2]
    K[:, 1, 2] = -k[:, 0]
    K[:, 2, 0] = -k[:, 1]
    K[:, 2, 1] = k[:, 0]

    # Rodrigues' formula: R = I + sin(θ)K + (1 - cos(θ))K²
    eye = np.eye(3)[None]  # (1, 3, 3)
    sin_t = np.sin(theta)[:, :, None]  # (N, 1, 1)
    cos_t = np.cos(theta)[:, :, None]
    R = eye + sin_t * K + (1 - cos_t) * (K @ K)

    return R.reshape(*shape, 3, 3)


def _mano_fk_core(
    rot_mats: np.ndarray,
    betas: Optional[np.ndarray],
    mano_data: dict,
    transl: Optional[np.ndarray] = None,
    return_verts: bool = False,
):
    """Core MANO forward kinematics from rotation matrices.

    Args:
        rot_mats: (16, 3, 3) rotation matrices (root + 15 hand joints).
        betas: (10,) shape parameters. If None, uses zeros.
        mano_data: Pre-loaded MANO npz data dict.
        transl: Optional (3,) global translation.
        return_verts: If True, also return 778 mesh vertices.

    Returns:
        joints: (21, 3) joint positions in OpenPose order.
        verts: (778, 3) mesh vertices (only if return_verts=True).
    """
    if betas is None:
        betas = np.zeros(10)

    v_template = mano_data["v_template"]  # (778, 3)
    shapedirs = mano_data["shapedirs"]  # (778, 3, 10)
    J_regressor = mano_data["J_regressor"]  # (16, 778)
    kintree = mano_data["kintree_table"].astype(int)  # (2, 16)
    weights = mano_data["weights"]  # (778, 16)
    posedirs = mano_data["posedirs"]  # (778, 3, 135)

    # Shape blend shapes
    v_shaped = v_template + shapedirs @ betas  # (778, 3)

    # Joint positions from shaped mesh
    J = J_regressor @ v_shaped  # (16, 3)

    # Pose blend shapes (rotation matrices minus identity, flattened)
    ident = np.eye(3)[None].repeat(15, axis=0)  # (15, 3, 3) — skip root
    pose_feature = (rot_mats[1:] - ident).reshape(135)  # (135,)
    v_posed = v_shaped + posedirs @ pose_feature  # (778, 3)

    # Forward kinematics: compute world transforms for each joint
    local_transforms = np.zeros((16, 4, 4))
    for i in range(16):
        local_transforms[i, :3, :3] = rot_mats[i]
        local_transforms[i, :3, 3] = J[i]
        local_transforms[i, 3, 3] = 1.0

    # Make transforms relative to parent
    parent = kintree[0]
    for i in range(1, 16):
        p = parent[i]
        if p == 4294967295:
            continue
        local_transforms[i, :3, 3] -= J[p]

    # Chain transforms
    world_transforms = np.zeros_like(local_transforms)
    world_transforms[0] = local_transforms[0]
    for i in range(1, 16):
        p = parent[i]
        if p == 4294967295:
            world_transforms[i] = local_transforms[i]
        else:
            world_transforms[i] = world_transforms[p] @ local_transforms[i]

    # Extract 16 base joint positions
    joints_16 = world_transforms[:, :3, 3]

    # LBS skinning: compute vertex positions
    inv_rest = np.zeros((16, 4, 4))
    inv_rest[:, :3, :3] = np.eye(3)
    inv_rest[:, :3, 3] = -J
    inv_rest[:, 3, 3] = 1.0

    skin_transforms = np.zeros((16, 4, 4))
    for i in range(16):
        skin_transforms[i] = world_transforms[i] @ inv_rest[i]

    T_blend = np.einsum("vj,jab->vab", weights, skin_transforms)
    v_hom = np.concatenate([v_posed, np.ones((778, 1))], axis=1)
    v_final = np.einsum("vab,vb->va", T_blend, v_hom)[:, :3]

    # Apply translation (MANO convention: subtract root, add transl)
    if transl is not None:
        root = joints_16[0].copy()
        joints_16 = joints_16 - root + transl
        v_final = v_final - root + transl

    # Extract 5 fingertip positions from vertices
    tip_ids = list(MANO_TIP_VERTEX_IDS.values())
    tips = v_final[tip_ids]

    # 16 base + 5 tips → reorder to OpenPose
    joints_21_mano = np.concatenate([joints_16, tips], axis=0)
    joints_21_openpose = joints_21_mano[MANO_TO_OPENPOSE]

    if return_verts:
        return joints_21_openpose, v_final
    return joints_21_openpose


def mano_forward_kinematics(
    hand_pose: np.ndarray,
    global_orient: np.ndarray,
    betas: Optional[np.ndarray] = None,
    mano_data: dict = None,
    transl: Optional[np.ndarray] = None,
    return_verts: bool = False,
):
    """Run MANO forward kinematics from axis-angle parameters.

    Args:
        hand_pose: (45,) axis-angle rotations for 15 hand joints.
        global_orient: (3,) axis-angle for global/wrist orientation.
        betas: (10,) shape parameters. If None, uses zeros.
        mano_data: Pre-loaded MANO npz data dict.
        transl: Optional (3,) global translation.
        return_verts: If True, also return 778 mesh vertices.

    Returns:
        joints: (21, 3) joint positions in OpenPose order.
        verts: (778, 3) mesh vertices (only if return_verts=True).
    """
    full_pose = np.concatenate([global_orient, hand_pose])  # (48,)
    rot_mats = rodrigues(full_pose.reshape(16, 3))  # (16, 3, 3)
    return _mano_fk_core(rot_mats, betas, mano_data, transl, return_verts)


def mano_forward_kinematics_rotmats(
    hand_pose: np.ndarray,
    global_orient: np.ndarray,
    betas: Optional[np.ndarray] = None,
    mano_data: dict = None,
    transl: Optional[np.ndarray] = None,
    return_verts: bool = False,
):
    """Run MANO forward kinematics from rotation matrix parameters.

    This accepts the VITRA3D format where rotations are stored as 3x3 matrices.

    Args:
        hand_pose: (15, 3, 3) rotation matrices for 15 hand joints.
        global_orient: (3, 3) rotation matrix for global/wrist orientation.
        betas: (10,) shape parameters. If None, uses zeros.
        mano_data: Pre-loaded MANO npz data dict.
        transl: Optional (3,) global translation.
        return_verts: If True, also return 778 mesh vertices.

    Returns:
        joints: (21, 3) joint positions in OpenPose order.
        verts: (778, 3) mesh vertices (only if return_verts=True).
    """
    rot_mats = np.concatenate([global_orient[None], hand_pose], axis=0)  # (16, 3, 3)
    return _mano_fk_core(rot_mats, betas, mano_data, transl, return_verts)


def _compute_mano_to_wuji_alignment(mano_data: dict, robot, side: str):
    """Compute the rotation + scale that aligns MANO canonical frame to Wuji frame.

    Uses Procrustes alignment on the 5 fingertip positions in each hand's
    canonical (identity/zero) pose.

    Returns:
        align_rot: (3, 3) rotation matrix from MANO canonical to Wuji frame.
        scale: float scaling factor (Wuji size / MANO size).
    """
    # MANO canonical joints (identity pose, no global rotation)
    identity_pose = np.eye(3)[None].repeat(15, axis=0)
    mano_canonical = mano_forward_kinematics_rotmats(
        identity_pose, np.eye(3), np.zeros(10), mano_data,
    )
    mc_rel = mano_canonical - mano_canonical[0]

    # Wuji zero-pose joints
    zero_qpos = np.zeros(robot.dof)
    robot.compute_forward_kinematics(zero_qpos)
    wuji_palm = robot.get_link_pose(robot.get_link_index(f"{side}_palm_link"))[:3, 3]

    # Fingertip correspondences
    tip_indices = [4, 8, 12, 16, 20]  # OpenPose tip indices
    mano_tips = mc_rel[tip_indices]
    wuji_tips = np.array([
        robot.get_link_pose(robot.get_link_index(f"{side}_finger{fn}_tip_link"))[:3, 3]
        - wuji_palm
        for fn in range(1, 6)
    ])

    # Scale factor
    scale = np.linalg.norm(wuji_tips, axis=1).mean() / np.linalg.norm(mano_tips, axis=1).mean()

    # SVD-based Procrustes rotation
    H = (mano_tips * scale).T @ wuji_tips
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    align_rot = Vt.T @ np.diag([1, 1, d]) @ U.T

    return align_rot, scale


class ManoToWujiRetargeter:
    """Retargets MANO hand poses to Wuji hand joint angles.

    Handles coordinate frame alignment (MANO → Wuji) and hand size scaling
    automatically via Procrustes alignment computed from rest-pose fingertips.

    Args:
        side: "right" or "left".
        mano_data_path: Path to MANO_RIGHT_clean.npz or MANO_LEFT_clean.npz.
        retarget_config_path: Path to dex-retargeting YAML config for Wuji hand.
        urdf_path: Path to Wuji hand URDF. If None, auto-detected.
    """

    def __init__(
        self,
        side: str = "right",
        mano_data_path: Optional[str] = None,
        retarget_config_path: Optional[str] = None,
        urdf_path: Optional[str] = None,
    ):
        self.side = side

        # Load MANO model data
        if mano_data_path is None:
            raise ValueError(
                "mano_data_path is required. Pass the path to MANO_RIGHT_clean.npz or "
                "MANO_LEFT_clean.npz. These can be obtained from the MANO project: "
                "https://mano.is.tue.mpg.de/"
            )
        self.mano_data = dict(np.load(mano_data_path, allow_pickle=True))

        # Load dex-retargeting config
        if retarget_config_path is None:
            retarget_config_path = str(_RETARGET_CFG_DIR / f"wuji_hand_{side}_dexpilot.yml")
        if urdf_path is None:
            urdf_path = str(_WUJI_URDF_DIR / f"{side}.urdf")

        from dex_retargeting.retargeting_config import RetargetingConfig

        config = RetargetingConfig.load_from_file(
            retarget_config_path,
            override={"urdf_path": urdf_path},
        )
        self.seq_retarget = config.build()

        self._free_joint_dof = 6 if config.add_dummy_free_joint else 0
        total_dof = self.seq_retarget.optimizer.robot.dof
        self._hand_dof = total_dof - self._free_joint_dof

        # Compute MANO→Wuji coordinate alignment (rotation + scale)
        self._align_rot, self._scale = _compute_mano_to_wuji_alignment(
            self.mano_data, self.seq_retarget.optimizer.robot, side,
        )

        # Warm-start the free joint at origin with identity orientation
        if self._free_joint_dof > 0:
            from dex_retargeting.constants import HandType
            hand_type = HandType.right if side == "right" else HandType.left
            self.seq_retarget.warm_start(
                np.zeros(3), np.array([1.0, 0, 0, 0]), hand_type,
            )

        print(f"[ManoToWujiRetargeter] Side={side}, hand_dof={self._hand_dof}, "
              f"scale={self._scale:.3f}")

    def _align_joints_to_wuji_frame(
        self,
        joints: np.ndarray,
        global_orient: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Transform MANO joints from world space to Wuji-aligned frame.

        Pipeline: world → wrist-relative → undo global orient → Procrustes align → scale.

        Args:
            joints: (21, 3) MANO joint positions in world space (OpenPose order).
            global_orient: (3, 3) MANO global orientation matrix. If None, assumes
                joints are already in MANO canonical frame (wrist-relative).

        Returns:
            (21, 3) joints in Wuji-aligned frame (wrist at origin).
        """
        j = joints - joints[0]  # wrist-relative
        if global_orient is not None:
            j = (global_orient.T @ j.T).T  # undo world orientation → MANO canonical
        j = (self._align_rot @ j.T).T * self._scale  # align to Wuji + scale
        return j

    def retarget_from_joint_positions(
        self,
        joint_positions: np.ndarray,
        global_orient: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Retarget from 21 OpenPose-ordered joint positions to Wuji joint angles.

        Automatically handles position, vector, and DexPilot retargeting formats
        based on the loaded config.

        Args:
            joint_positions: (21, 3) joint positions in OpenPose order (world space).
            global_orient: (3, 3) MANO global orientation matrix for coordinate
                alignment. If None, joints are assumed to already be in Wuji frame.

        Returns:
            (N,) Wuji hand joint angles where N is the hand DOF (typically 20).
        """
        j_aligned = self._align_joints_to_wuji_frame(
            joint_positions, global_orient,
        )

        indices = self.seq_retarget.optimizer.target_link_human_indices
        rtype = str(self.seq_retarget.optimizer.retargeting_type)

        if rtype == "POSITION":
            # Position: select absolute positions
            selected = j_aligned[indices]  # indices is (N,)
        else:
            # Vector / DexPilot: compute direction vectors
            # indices is (2, N) — [origin_indices, task_indices]
            origin_pos = j_aligned[indices[0]]  # (N, 3)
            task_pos = j_aligned[indices[1]]     # (N, 3)
            selected = task_pos - origin_pos     # direction vectors (N, 3)

        robot_qpos = self.seq_retarget.retarget(selected)
        return robot_qpos[self._free_joint_dof:]

    def retarget_from_mano_rotmats(
        self,
        hand_pose: np.ndarray,
        global_orient: np.ndarray,
        betas: Optional[np.ndarray] = None,
        transl: Optional[np.ndarray] = None,
        return_joints_and_verts: bool = False,
    ):
        """Retarget from MANO rotation matrix parameters to Wuji joint angles.

        Accepts VITRA3D format. Handles coordinate alignment automatically.

        Args:
            hand_pose: (15, 3, 3) rotation matrices for 15 hand joints.
            global_orient: (3, 3) rotation matrix for global/wrist orientation.
            betas: (10,) shape parameters. If None, uses zeros.
            transl: (3,) global translation. If None, uses zeros.
            return_joints_and_verts: If True, also return (joints_21, verts_778)
                in the original world frame.

        Returns:
            wuji_angles: (N,) Wuji hand joint angles.
            joints: (21, 3) world-frame joints (only if return_joints_and_verts).
            verts: (778, 3) world-frame mesh vertices (only if return_joints_and_verts).
        """
        result = mano_forward_kinematics_rotmats(
            hand_pose, global_orient, betas, self.mano_data, transl,
            return_verts=return_joints_and_verts,
        )
        if return_joints_and_verts:
            joints_world, verts = result
        else:
            joints_world = result

        angles = self.retarget_from_joint_positions(joints_world, global_orient)

        if return_joints_and_verts:
            return angles, joints_world, verts
        return angles

    def retarget_from_mano_params(
        self,
        hand_pose: np.ndarray,
        global_orient: np.ndarray,
        betas: Optional[np.ndarray] = None,
        transl: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Retarget from MANO axis-angle parameters to Wuji joint angles.

        Args:
            hand_pose: (45,) axis-angle rotations for 15 hand joints.
            global_orient: (3,) axis-angle for global wrist orientation.
            betas: (10,) shape parameters. If None, uses zeros.
            transl: (3,) global translation. If None, uses zeros.

        Returns:
            (N,) Wuji hand joint angles.
        """
        joints_21 = mano_forward_kinematics(
            hand_pose, global_orient, betas, self.mano_data, transl
        )
        # Convert axis-angle to rotation matrix for alignment
        go_mat = rodrigues(global_orient.reshape(1, 3))[0]
        return self.retarget_from_joint_positions(joints_21, go_mat)

    def reset(self):
        """Reset the retargeting optimizer state."""
        self.seq_retarget.reset()
        if self._free_joint_dof > 0:
            from dex_retargeting.constants import HandType
            hand_type = HandType.right if self.side == "right" else HandType.left
            self.seq_retarget.warm_start(
                np.zeros(3), np.array([1.0, 0, 0, 0]), hand_type,
            )
