import numpy as np, os, random, json
import matplotlib.pyplot as plt
from tqdm import tqdm

class CubeGenerator:
    def __init__(self, points_per_face=500, noise_intensity=0.03, scale_range=(0.8,1.2),
                 density_variation=0.15, min_points_per_face=300):
        self.points_per_face = points_per_face
        self.noise = noise_intensity
        self.scale_range = scale_range
        self.density_variation = density_variation
        self.min_points = min_points_per_face
        self.faces = [
            {"normal": np.array([+1,0,0]), "label":0},
            {"normal": np.array([-1,0,0]), "label":1},
            {"normal": np.array([0,+1,0]), "label":2},
            {"normal": np.array([0,-1,0]), "label":3},
            {"normal": np.array([0,0,+1]), "label":4},
            {"normal": np.array([0,0,-1]), "label":5}
        ]
        self.stats = {"total_cubes":0, "total_points":0, "points_per_class":[0]*6,
                      "min_points_cube": float('inf'), "max_points_cube":0}

    def _basis(self, n):
        if abs(n[0]) == 1: return np.array([0,1,0]), np.array([0,0,1])
        if abs(n[1]) == 1: return np.array([1,0,0]), np.array([0,0,1])
        return np.array([1,0,0]), np.array([0,1,0])

    def _rotation_matrix(self):
        def Rx(a): return np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
        def Ry(a): return np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
        def Rz(a): return np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
        ax, ay, az = np.random.uniform(0, 2*np.pi, 3)
        return Rz(az) @ Ry(ay) @ Rx(ax)

    def _face_points(self, c, u, v, n_pts, scale, noise):
        u_coords = np.random.uniform(-1,1,(n_pts,1))
        v_coords = np.random.uniform(-1,1,(n_pts,1))
        pts = c + u_coords*u*scale + v_coords*v*scale
        return pts + np.random.normal(0, noise, pts.shape)

    def generate_single_cube(self, validate=True):
        scale = np.random.uniform(*self.scale_range)
        noise = self.noise * np.random.uniform(0.7,1.3)
        R = self._rotation_matrix()
        cube = []
        class_counts = [0]*6

        for face in self.faces:
            n, label = face["normal"], face["label"]
            num_pts = max(self.min_points, int(self.points_per_face * np.random.uniform(1 - self.density_variation, 1 + self.density_variation)))
            c = n * scale
            u, v = self._basis(n)
            pts = self._face_points(c, u, v, num_pts, scale, noise)
            pts = pts @ R.T
            labeled = np.hstack([pts, np.full((num_pts,1), label)])
            cube.append(labeled)
            class_counts[label] = num_pts

        cube = np.vstack(cube)
        np.random.shuffle(cube)
        if validate: self._validate(cube, class_counts)
        self._update_stats(cube, class_counts)
        return cube

    def _validate(self, cube, class_counts):
        assert cube.shape[1] == 4
        labels = cube[:,3].astype(int)
        assert set(labels) == set(range(6))
        assert not np.isnan(cube[:,:3]).any()
        assert not np.isinf(cube[:,:3]).any()
        for i in range(6): assert np.sum(labels==i) >= self.min_points

    def _update_stats(self, cube, class_counts):
        self.stats["total_cubes"] += 1
        self.stats["total_points"] += cube.shape[0]
        for i, n in enumerate(class_counts): self.stats["points_per_class"][i] += n
        self.stats["min_points_cube"] = min(self.stats["min_points_cube"], cube.shape[0])
        self.stats["max_points_cube"] = max(self.stats["max_points_cube"], cube.shape[0])

    def generate_dataset(self, num_cubes=1000, output_dir="data/cubes_kpconv", seed=42,
                         save_stats=True, create_visualizations=False):
        np.random.seed(seed); random.seed(seed)
        os.makedirs(output_dir, exist_ok=True)
        for i in tqdm(range(num_cubes), desc="Cubes"):
            try:
                cube = self.generate_single_cube(validate=(i<10))
                np.savetxt(os.path.join(output_dir, f"cube_{i:05d}.txt"), cube, fmt="%.6f %.6f %.6f %d")
            except Exception as e:
                print(f"Erreur {i}: {e}")
                continue
        if save_stats: self._save_stats(output_dir)
        if create_visualizations: self._visualize(output_dir)

    def _save_stats(self, output_dir):
        s = self.stats.copy()
        if s["total_cubes"] > 0:
            s["avg_points_per_cube"] = s["total_points"] / s["total_cubes"]
            s["points_distribution"] = [x/s["total_points"] for x in s["points_per_class"]]
        with open(os.path.join(output_dir, "dataset_statistics.json"), 'w') as f:
            json.dump(s, f, indent=2)

    def _visualize(self, output_dir, num_examples=3):
        from mpl_toolkits.mplot3d import Axes3D
        colors = ['red','blue','green','orange','purple','cyan']
        fig = plt.figure(figsize=(15,5))
        for i in range(min(num_examples,3)):
            path = os.path.join(output_dir, f"cube_{i:05d}.txt")
            if not os.path.exists(path): continue
            data = np.loadtxt(path)
            pts, lbls = data[:,:3], data[:,3].astype(int)
            ax = fig.add_subplot(1,3,i+1,projection='3d')
            for c in range(6):
                mask = lbls == c
                ax.scatter(pts[mask,0], pts[mask,1], pts[mask,2], c=colors[c], s=1, alpha=0.6)
            ax.set_xlim([-1.5,1.5]); ax.set_ylim([-1.5,1.5]); ax.set_zlim([-1.5,1.5])
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "examples_visualization.png"), dpi=300)
        plt.show()

def main():
    CubeGenerator(points_per_face=450, noise_intensity=0.025,
                  scale_range=(0.8, 1.2), density_variation=0.15,
                  min_points_per_face=350).generate_dataset(
        num_cubes=1200, output_dir="data/cubes_kpconv",
        seed=42, save_stats=True, create_visualizations=True)

if __name__ == "__main__":
    main()
