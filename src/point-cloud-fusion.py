# ============================================================
# 3D Point Cloud Merging Demo (Kaggle)
# ============================================================

import open3d as o3d
import numpy as np
import zipfile
import os
from IPython.display import FileLink, display

# -----------------------------
# 1) Load demo point clouds
# -----------------------------
def load_demo_pointclouds():
    """Load two example point clouds from Open3D demo dataset."""
    dataset = o3d.data.DemoICPPointClouds()
    pcd1 = o3d.io.read_point_cloud(dataset.paths[0])
    pcd2 = o3d.io.read_point_cloud(dataset.paths[1])
    print(f"Loaded {len(pcd1.points)} and {len(pcd2.points)} points")
    return pcd1, pcd2

# -----------------------------
# 2) ICP alignment
# -----------------------------
def align_pointclouds(pcd1, pcd2, threshold=0.02):
    """Align two point clouds using ICP."""
    trans_init = np.eye(4)
    reg_p2p = o3d.pipelines.registration.registration_icp(
        pcd2, pcd1, threshold, trans_init,
        o3d.pipelines.registration.TransformationEstimationPointToPoint())
    print("ICP transformation:\n", reg_p2p.transformation)
    pcd2.transform(reg_p2p.transformation)
    return pcd1, pcd2

# -----------------------------
# 3) Merge and downsample
# -----------------------------
def merge_and_downsample(pcd1, pcd2, voxel_size=0.01):
    """Merge two point clouds, downsample, add color, save as ASCII PLY."""
    merged = pcd1 + pcd2
    merged_down = merged.voxel_down_sample(voxel_size=voxel_size)
    merged_down.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30)
    )
    merged_down.paint_uniform_color([0.6, 0.6, 0.6])
    o3d.io.write_point_cloud("merged_pointcloud.ply", merged_down, write_ascii=True)
    print("Merged point cloud saved as merged_pointcloud.ply (ASCII)")
    return merged_down

# -----------------------------
# 4) Mesh reconstruction
# -----------------------------
def reconstruct_mesh(pcd, radii=[0.01, 0.02, 0.04]):
    """Reconstruct mesh using Ball Pivoting and save as PLY."""
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd, o3d.utility.DoubleVector(radii))
    o3d.io.write_triangle_mesh("merged_mesh.ply", mesh)
    print("Mesh saved as merged_mesh.ply")
    return mesh

# -----------------------------
# 5) Create ZIP for download
# -----------------------------
def make_results_zip(out_name="results.zip"):
    """Create ZIP archive with all PLY files."""
    files = [f for f in os.listdir() if f.endswith(".ply")]
    with zipfile.ZipFile(out_name, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f)
    print(f"Archive created: {out_name}")
    return out_name

# -----------------------------
# 6) Main workflow
# -----------------------------
def main():
    # Load demo point clouds
    pcd1, pcd2 = load_demo_pointclouds()

    # Align clouds using ICP
    pcd1, pcd2 = align_pointclouds(pcd1, pcd2)

    # Merge and downsample
    merged = merge_and_downsample(pcd1, pcd2)

    # Reconstruct mesh
    mesh = reconstruct_mesh(merged)

    # Create ZIP archive
    zip_path = make_results_zip()

    # Provide download link in notebook
    try:
        display(FileLink(zip_path))
    except Exception:
        print(f"Results saved to: {zip_path}")

# ============================================================
# Run main
# ============================================================
if __name__ == "__main__":
    main()
  
