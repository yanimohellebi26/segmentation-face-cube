import numpy as np
import os
import random
from tqdm import tqdm
import time

class CubeGenerator:
    def __init__(self, 
                 base_points_per_face=400,
                 noise_intensity=0.02,
                 scale_range=(0.7, 1.3),
                 density_variation=0.2):
        self.base_points_per_face = base_points_per_face
        self.noise_intensity = noise_intensity
        self.scale_range = scale_range
        self.density_variation = density_variation
        
        self.faces = [
            {"normal": np.array([1, 0, 0]), "label": 0},
            {"normal": np.array([-1, 0, 0]), "label": 1},
            {"normal": np.array([0, 1, 0]), "label": 2},
            {"normal": np.array([0, -1, 0]), "label": 3},
            {"normal": np.array([0, 0, 1]), "label": 4},
            {"normal": np.array([0, 0, -1]), "label": 5}
        ]
        
    def get_face_vectors(self, normal):
        if abs(normal[0]) == 1:
            return np.array([0, 1, 0]), np.array([0, 0, 1])
        elif abs(normal[1]) == 1:
            return np.array([1, 0, 0]), np.array([0, 0, 1])
        else:
            return np.array([1, 0, 0]), np.array([0, 1, 0])
    
    def random_rotation_matrix(self):
        rx, ry, rz = np.random.uniform(0, 2*np.pi, 3)
        Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        return Rz @ Ry @ Rx
    
    def generate_points_on_face(self, center, u, v, n_points, scale, noise_std):
        du = np.random.uniform(-1, 1, (n_points, 1)) * scale
        dv = np.random.uniform(-1, 1, (n_points, 1)) * scale
        base_points = center + du * u + dv * v
        noise = np.random.normal(0, noise_std, base_points.shape)
        return base_points + noise

    def generate_single_cube(self):
        all_points = []
        cube_scale = np.random.uniform(*self.scale_range)
        noise_std = self.noise_intensity * np.random.uniform(0.5, 1.5)
        rot = self.random_rotation_matrix()
        points_variation = np.random.uniform(1 - self.density_variation, 1 + self.density_variation)
        n_points = int(self.base_points_per_face * points_variation)

        for face in self.faces:
            normal = face["normal"]
            label = face["label"]
            center = normal * cube_scale
            u, v = self.get_face_vectors(normal)

            face_pts = self.generate_points_on_face(center, u, v, n_points, cube_scale, noise_std)
            face_pts = face_pts @ rot.T  # Rotation

            labels = np.full((face_pts.shape[0], 1), label)
            labeled_pts = np.hstack((face_pts, labels))
            all_points.append(labeled_pts)

        all_points = np.vstack(all_points)
        np.random.shuffle(all_points)
        return all_points

    def generate_dataset(self, num_cubes=1000, output_dir="data/cubes_kpconv", seed=42):
        np.random.seed(seed)
        random.seed(seed)
        os.makedirs(output_dir, exist_ok=True)

        print(f"🔧 Génération de {num_cubes} cubes dans : {output_dir}")
        for i in tqdm(range(num_cubes)):
            pts = self.generate_single_cube()
            path = os.path.join(output_dir, f"cube_{i}.txt")
            np.savetxt(path, pts, fmt="%.6f %.6f %.6f %d")

        print("Génération terminée.")
if __name__ == "__main__":
    generator = CubeGenerator(
        base_points_per_face=400,
        noise_intensity=0.02,
        scale_range=(0.7, 1.3),
        density_variation=0.2
    )

    generator.generate_dataset(num_cubes=1000, output_dir="data/cubes_kpconv", seed=42)
