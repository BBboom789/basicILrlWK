import trimesh
import os
import glob

# Paths relative to where we run the script (mujoco dir)
src_dir = "../meshes/visual"
dst_dir = "../meshes/visual_obj"
os.makedirs(dst_dir, exist_ok=True)

files = glob.glob(os.path.join(src_dir, "*.dae"))
print(f"Found {len(files)} DAE files")

for f in files:
    name = os.path.basename(f).replace(".dae", ".obj")
    dst_path = os.path.join(dst_dir, name)

    try:
        print(f"Converting {f}...")
        mesh = trimesh.load(f, force="scene")

        # If it's a scene (likely for DAE), merge all geometries into one mesh
        if isinstance(mesh, trimesh.Scene):
            # concatenate=True dumps a single Trimesh object merging all geometries in the scene
            mesh = mesh.dump(concatenate=True)

        # Fix normals (recompute to point outwards) to prevent "transparency" (backface culling)
        mesh.fix_normals()

        # Export
        mesh.export(dst_path)
        print(f"Saved {dst_path}")
    except Exception as e:
        print(f"Failed to convert {f}: {e}")
