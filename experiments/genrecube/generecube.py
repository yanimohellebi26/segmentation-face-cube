import numpy as np
import os
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
import time

class CubeGenerator:
    def __init__(self, base_points_per_face=400, noise_intensity=0.02, scale_range=(0.7, 1.3), density_variation=0.2):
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
        self.generation_stats = {
            'total_cubes': 0,
            'total_points': 0,
            'avg_points_per_cube': 0,
            'scale_distribution': [],
            'points_per_face_distribution': []
        }

    def get_face_basis_vectors(self, normal):
        normal = np.array(normal)
        if abs(normal[0]) == 1:
            u, v = [0, 1, 0], [0, 0, 1]
        elif abs(normal[1]) == 1:
            u, v = [1, 0, 0], [0, 0, 1]
        else:
            u, v = [1, 0, 0], [0, 1, 0]
        return np.array(u), np.array(v)

    def generate_random_points_on_face(self, center, u_vec, v_vec, num_points, cube_scale, noise_std):
        points = []
        for _ in range(num_points):
            du = np.random.uniform(-1.0, 1.0) * cube_scale
            dv = np.random.uniform(-1.0, 1.0) * cube_scale
            base_point = center + du * u_vec + dv * v_vec
            noisy_point = base_point + np.random.normal(0, noise_std, 3)
            points.append(noisy_point)
        return np.array(points)

    def generate_variable_density_points(self, center, u_vec, v_vec, base_points, cube_scale, noise_std):
        points = []
        uniform_pts = self.generate_random_points_on_face(center, u_vec, v_vec, int(base_points * 0.6), cube_scale, noise_std)
        points.extend(uniform_pts)
        for _ in range(base_points - int(base_points * 0.6)):
            edge_type = np.random.choice(['corner', 'top', 'bottom', 'left', 'right'])
            if edge_type == 'corner':
                du = np.random.choice([-1, 1]) * np.random.uniform(0.7, 1.0) * cube_scale
                dv = np.random.choice([-1, 1]) * np.random.uniform(0.7, 1.0) * cube_scale
            elif edge_type in ['top', 'bottom']:
                du = np.random.uniform(-1.0, 1.0) * cube_scale
                dv = (1.0 if edge_type == 'top' else -1.0) * np.random.uniform(0.8, 1.0) * cube_scale
            else:
                du = (1.0 if edge_type == 'right' else -1.0) * np.random.uniform(0.8, 1.0) * cube_scale
                dv = np.random.uniform(-1.0, 1.0) * cube_scale
            base_point = center + du * u_vec + dv * v_vec
            noisy_point = base_point + np.random.normal(0, noise_std * 1.5, 3)
            points.append(noisy_point)
        return np.array(points)

    def generate_rotation_matrix(self):
        rx, ry, rz = [np.random.uniform(0, 2 * np.pi) for _ in range(3)]
        Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        return Rz @ Ry @ Rx

    def generate_single_cube(self, cube_id=0):
        cube_scale = np.random.uniform(*self.scale_range)
        points_variation = np.random.uniform(1 - self.density_variation, 1 + self.density_variation)
        current_points = int(self.base_points_per_face * points_variation)
        current_noise = self.noise_intensity * np.random.uniform(0.5, 1.5)
        R = self.generate_rotation_matrix()
        all_points = []
        for face in self.faces:
            normal, label = face["normal"], face["label"]
            center = normal * cube_scale
            u, v = self.get_face_basis_vectors(normal)
            pts = self.generate_variable_density_points(center, u, v, current_points, cube_scale, current_noise)
            pts = pts @ R.T
            all_points.extend([[p[0], p[1], p[2], label] for p in pts])
        all_points = np.array(all_points)
        np.random.shuffle(all_points)
        self.generation_stats['scale_distribution'].append(cube_scale)
        self.generation_stats['points_per_face_distribution'].append(current_points)
        return all_points

    def generate_dataset(self, num_cubes, output_dir, seed=42):
        np.random.seed(seed); random.seed(seed)
        os.makedirs(output_dir, exist_ok=True)
        start = time.time()
        total = 0
        for cube_id in tqdm(range(num_cubes), desc="Génération des cubes"):
            pts = self.generate_single_cube(cube_id)
            np.savetxt(os.path.join(output_dir, f"cube_{cube_id}.txt"), pts, fmt="%.6f %.6f %.6f %d")
            total += len(pts)
        self.generation_stats.update({
            'total_cubes': num_cubes,
            'total_points': total,
            'avg_points_per_cube': total / num_cubes
        })
        print(f"\n{total:,} points générés en {time.time() - start:.2f}s")
        return self.generation_stats

if __name__ == "__main__":
    gen = CubeGenerator()
    stats = gen.generate_dataset(num_cubes=1000, output_dir="data/cubes_improved/", seed=42)
