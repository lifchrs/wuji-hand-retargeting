"""Render MANO vs retargeted Wuji skeleton comparison video from VITRA3D data.

No Isaac Sim required. Uses matplotlib 3D plots.

Usage:
    python examples/vitra3d_wuji_comparison.py --vitra3d_file /path/to/annotations.npy --mano_data /path/to/MANO_RIGHT_clean.npz
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path

# Add repo root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from wuji_retargeting import ManoToWujiRetargeter, mano_forward_kinematics_rotmats

SIDE = "right"

BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]
FINGER_COLORS = ["#e74c3c", "#e67e22", "#2ecc71", "#3498db", "#9b59b6"]

SKEL_LINKS_TEMPLATE = [
    "{s}_palm_link",
    "{s}_finger1_link1", "{s}_finger1_link3", "{s}_finger1_link4", "{s}_finger1_tip_link",
    "{s}_finger2_link1", "{s}_finger2_link3", "{s}_finger2_link4", "{s}_finger2_tip_link",
    "{s}_finger3_link1", "{s}_finger3_link3", "{s}_finger3_link4", "{s}_finger3_tip_link",
    "{s}_finger4_link1", "{s}_finger4_link3", "{s}_finger4_link4", "{s}_finger4_tip_link",
    "{s}_finger5_link1", "{s}_finger5_link3", "{s}_finger5_link4", "{s}_finger5_tip_link",
]


def bone_color(i0, i1):
    mx = max(i0, i1)
    if mx <= 4: return FINGER_COLORS[0]
    if mx <= 8: return FINGER_COLORS[1]
    if mx <= 12: return FINGER_COLORS[2]
    if mx <= 16: return FINGER_COLORS[3]
    return FINGER_COLORS[4]


def main():
    parser = argparse.ArgumentParser(description="VITRA3D MANO vs Wuji comparison.")
    parser.add_argument("--vitra3d_file", type=str, required=True, help="Path to VITRA3D annotation .npy file.")
    parser.add_argument("--mano_data", type=str, required=True, help="Path to MANO_RIGHT_clean.npz.")
    parser.add_argument("--output_dir", type=str, default="./output", help="Output directory for videos.")
    parser.add_argument("--fps", type=int, default=5)
    args = parser.parse_args()

    retargeter = ManoToWujiRetargeter(side=SIDE, mano_data_path=args.mano_data)
    robot = retargeter.seq_retarget.optimizer.robot

    skel_links = [t.format(s=SIDE) for t in SKEL_LINKS_TEMPLATE]
    skel_ids = {n: robot.get_link_index(n) for n in skel_links}

    # Load VITRA3D data
    print("Loading VITRA3D data...", flush=True)
    vitra_data = np.load(args.vitra3d_file, allow_pickle=True).item()
    hand = vitra_data[SIDE]
    mano_data = dict(np.load(args.mano_data, allow_pickle=True))
    N_FRAMES = hand['hand_pose'].shape[0]
    print(f"Processing {N_FRAMES} frames...", flush=True)

    data = []
    for i in range(N_FRAMES):
        hp = hand['hand_pose'][i]
        go = hand['global_orient_worldspace'][i]
        joints_fk = mano_forward_kinematics_rotmats(
            hp, go, hand['beta'], mano_data, hand['transl_worldspace'][i],
        )
        mano = joints_fk

        angles = retargeter.retarget_from_joint_positions(mano, go)

        full_qpos = np.zeros(robot.dof)
        full_qpos[retargeter._free_joint_dof:] = angles
        robot.compute_forward_kinematics(full_qpos)

        positions = {}
        for name, lidx in skel_ids.items():
            pose = robot.get_link_pose(lidx)
            positions[name] = pose[:3, 3].copy()

        s = SIDE
        wuji_skel = np.zeros((21, 3))
        wuji_skel[0] = positions[f"{s}_palm_link"]
        for si, fn in [(1, "finger1"), (5, "finger2"), (9, "finger3"), (13, "finger4"), (17, "finger5")]:
            wuji_skel[si]   = positions[f"{s}_{fn}_link1"]
            wuji_skel[si+1] = positions[f"{s}_{fn}_link3"]
            wuji_skel[si+2] = positions[f"{s}_{fn}_link4"]
            wuji_skel[si+3] = positions[f"{s}_{fn}_tip_link"]

        j_aligned = retargeter._align_joints_to_wuji_frame(mano, go)
        tip_openpose = [4, 8, 12, 16, 20]
        palm_pos = positions[f"{s}_palm_link"]
        mano_tips = j_aligned[tip_openpose]
        wuji_tips = np.array([
            positions[f"{s}_finger{fn}_tip_link"] - palm_pos for fn in range(1, 6)
        ])
        tip_errs = np.linalg.norm(mano_tips - wuji_tips, axis=1)

        data.append({
            "mano": mano.copy(),
            "wuji_skel": wuji_skel.copy(),
            "target_err_cm": tip_errs.mean() * 100,
        })
        print(f"  Frame {i+1}/{N_FRAMES}: tip_err={tip_errs.mean()*1000:.1f}mm", flush=True)

    del robot, retargeter, skel_ids
    import gc; gc.collect()
    print("Rendering video...", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Compute global axis limits
    all_mc, all_wc = [], []
    for d in data:
        wrist = d["mano"][0:1]
        mc = d["mano"] - wrist
        wc = d["wuji_skel"] - wrist
        scale = np.max(np.linalg.norm(mc, axis=1))
        mc /= scale; wc /= scale
        all_mc.append(mc); all_wc.append(wc)
    all_pts = np.concatenate(all_mc + all_wc, axis=0)
    global_mid = all_pts.mean(axis=0)
    global_r = np.max(all_pts.max(0) - all_pts.min(0)) / 2 + 0.15

    frames_side = []
    frames_overlay = []

    for idx, d in enumerate(data):
        mano = d["mano"]
        wuji_skel = d["wuji_skel"]
        err_cm = d["target_err_cm"]

        wrist = mano[0:1]
        mc = mano - wrist
        wc = wuji_skel - wrist
        scale = np.max(np.linalg.norm(mc, axis=1))
        mc /= scale; wc /= scale

        # Side-by-side
        fig = plt.figure(figsize=(14, 6), dpi=100)
        for panel, (pts, title) in enumerate([(mc, "MANO (VITRA3D)"), (wc, "Wuji (Retargeted)")]):
            ax = fig.add_subplot(1, 2, panel + 1, projection="3d")
            for i0, i1 in BONES:
                c = bone_color(i0, i1)
                ax.plot3D([pts[i0,0],pts[i1,0]], [pts[i0,1],pts[i1,1]], [pts[i0,2],pts[i1,2]], color=c, linewidth=2.5)
            ax.scatter3D(pts[:,0], pts[:,1], pts[:,2], c="black", s=25, zorder=5, depthshade=False)
            ax.scatter3D([pts[0,0]], [pts[0,1]], [pts[0,2]], c="red", s=50, zorder=6, marker="D", depthshade=False)
            ax.set_xlim(global_mid[0]-global_r, global_mid[0]+global_r)
            ax.set_ylim(global_mid[1]-global_r, global_mid[1]+global_r)
            ax.set_zlim(global_mid[2]-global_r, global_mid[2]+global_r)
            ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
            ax.set_title(title, fontsize=13, fontweight="bold")
            ax.view_init(elev=20, azim=-60)

        fig.suptitle(f"VITRA3D -> Wuji  Frame {idx + 1}/{N_FRAMES}  (tip err: {err_cm:.1f}cm)", fontsize=15, y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()
        plt.close(fig)
        frames_side.append(img)

        # Overlay
        fig = plt.figure(figsize=(8, 7), dpi=100)
        ax = fig.add_subplot(111, projection="3d")
        for i0, i1 in BONES:
            c = bone_color(i0, i1)
            ax.plot3D([mc[i0,0],mc[i1,0]], [mc[i0,1],mc[i1,1]], [mc[i0,2],mc[i1,2]], color=c, lw=2, alpha=0.4)
            ax.plot3D([wc[i0,0],wc[i1,0]], [wc[i0,1],wc[i1,1]], [wc[i0,2],wc[i1,2]], color=c, lw=2.5, alpha=0.9, linestyle="--")
        ax.scatter3D(mc[:,0], mc[:,1], mc[:,2], c="#3498db", s=15, alpha=0.5, label="MANO", depthshade=False)
        ax.scatter3D(wc[:,0], wc[:,1], wc[:,2], c="#e74c3c", s=20, alpha=0.9, label="Wuji", depthshade=False)
        ax.legend(fontsize=11)
        ax.set_xlim(global_mid[0]-global_r, global_mid[0]+global_r)
        ax.set_ylim(global_mid[1]-global_r, global_mid[1]+global_r)
        ax.set_zlim(global_mid[2]-global_r, global_mid[2]+global_r)
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.view_init(elev=20, azim=-60)
        ax.set_title(f"MANO vs Wuji  Frame {idx+1}/{N_FRAMES}  (tip err: {err_cm:.1f}cm)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()
        plt.close(fig)
        frames_overlay.append(img)

        print(f"  Rendered {idx+1}/{N_FRAMES}", flush=True)

    # Save videos
    import cv2
    os.makedirs(args.output_dir, exist_ok=True)

    for frames, name, label in [
        (frames_side, "vitra3d_wuji_comparison.mp4", "side-by-side"),
        (frames_overlay, "vitra3d_wuji_overlay.mp4", "overlay"),
    ]:
        path = os.path.join(args.output_dir, name)
        h, w = frames[0].shape[:2]
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
        for f in frames:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()
        print(f"Saved {label}: {path} ({len(frames)} frames, {args.fps}fps)", flush=True)

    print("Done!", flush=True)


if __name__ == "__main__":
    main()
