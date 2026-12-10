import numpy as np
import os
import random
from tqdm import tqdm

class FixedCubeGenerator:
    def __init__(self, points_per_face=400, noise_intensity=0.02, scale_range=(0.9, 1.1), density_variation=0.1):
        self.points_per_face = points_per_face
        self.noise_intensity = noise_intensity
        self.scale_range = scale_range
        self.density_variation = density_variation
        self.faces = [
            {"normal": np.array([1.0, 0.0, 0.0]), "label": 0},
            {"normal": np.array([-1.0, 0.0, 0.0]), "label": 1},
            {"normal": np.array([0.0, 1.0, 0.0]), "label": 2},
            {"normal": np.array([0.0, -1.0, 0.0]), "label": 3},
            {"normal": np.array([0.0, 0.0, 1.0]), "label": 4},
            {"normal": np.array([0.0, 0.0, -1.0]), "label": 5}
        ]

    def _get_face_vectors(self, normal):
        if abs(normal[0]) == 1:
            return np.array([0, 1, 0]), np.array([0, 0, 1])
        elif abs(normal[1]) == 1:
            return np.array([1, 0, 0]), np.array([0, 0, 1])
        else:
            return np.array([1, 0, 0]), np.array([0, 1, 0])

    def _generate_face_points(self, face_center, u_vec, v_vec, num_points, cube_scale, noise_std):
        u_coords = np.random.uniform(-1.0, 1.0, (num_points, 1))
        v_coords = np.random.uniform(-1.0, 1.0, (num_points, 1))
        face_points = (face_center.reshape(1, 3) + 
                      u_coords * u_vec.reshape(1, 3) * cube_scale + 
                      v_coords * v_vec.reshape(1, 3) * cube_scale)
        noise = np.random.normal(0, noise_std, face_points.shape)
        return face_points + noise

    def generate_single_cube(self, apply_rotation=True):
        cube_scale = np.random.uniform(*self.scale_range)
        noise_std = self.noise_intensity * cube_scale
        if apply_rotation:
            angle = np.random.uniform(-np.pi/8, np.pi/8)
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rotation_matrix = np.array([
                [cos_a, -sin_a, 0],
                [sin_a, cos_a, 0], 
                [0, 0, 1]
            ])
        else:
            rotation_matrix = np.eye(3)
        all_points = []
        for face in self.faces:
            normal = face["normal"]
            label = face["label"]
            density_factor = np.random.uniform(1 - self.density_variation, 1 + self.density_variation)
            num_points = int(self.points_per_face * density_factor)
            face_center = normal * cube_scale
            u_vec, v_vec = self._get_face_vectors(normal)
            face_points = self._generate_face_points(face_center, u_vec, v_vec, num_points, cube_scale, noise_std)
            rotated_points = face_points @ rotation_matrix.T
            labels_column = np.full((rotated_points.shape[0], 1), label)
            labeled_points = np.hstack((rotated_points, labels_column))
            all_points.append(labeled_points)
        cube_data = np.vstack(all_points)
        np.random.shuffle(cube_data)
        return cube_data

    def generate_dataset(self, num_cubes=1000, output_dir="data/cubes_fixed", apply_rotation=False, seed=42):
        np.random.seed(seed)
        random.seed(seed)
        os.makedirs(output_dir, exist_ok=True)
        for i in tqdm(range(num_cubes)):
            cube_data = self.generate_single_cube(apply_rotation=apply_rotation)
            output_path = os.path.join(output_dir, f"cube_{i:05d}.txt")
            np.savetxt(output_path, cube_data, fmt="%.6f %.6f %.6f %d")

if __name__ == "__main__":
    gen = FixedCubeGenerator()
    gen.generate_dataset(num_cubes=800, output_dir="data/cubes_fixed", apply_rotation=True)
