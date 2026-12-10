import os
import torch
from torch.utils.data import Dataset
import numpy as np
from sklearn.model_selection import train_test_split

class CubeDatasetKPConv(Dataset):
    def __init__(self, file_list, transform=None):
       
        self.files = file_list
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]
        data = np.loadtxt(file_path)

        points = data[:, :3].astype(np.float32)  # [N, 3]
        labels = data[:, 3].astype(np.int64)     # [N]

        # Normalisation (centrer et mettre à l'échelle)
        points = points - np.mean(points, axis=0)
        max_dist = np.max(np.linalg.norm(points, axis=1))
        points = points / max_dist

        # Dummy features pour KPConv (valeurs constantes)
        features = np.ones((points.shape[0], 1), dtype=np.float32)  # [N, 1]

        if self.transform:
            points = self.transform(points)

        return {
            'points': torch.tensor(points, dtype=torch.float32),       # [N, 3]
            'features': torch.tensor(features, dtype=torch.float32),   # [N, 1]
            'labels': torch.tensor(labels, dtype=torch.long)           # [N]
        }

def split_dataset(root_dir, val_ratio=0.2, test_ratio=0.1, seed=42):
    """
    Divise les fichiers en train/val/test.
    Returns trois listes de fichiers.
    """
    files = [os.path.join(root_dir, f) for f in os.listdir(root_dir) if f.endswith('.txt')]
    files.sort()  # pour reproductibilité
    train_files, valtest_files = train_test_split(files, test_size=val_ratio + test_ratio, random_state=seed)
    val_files, test_files = train_test_split(valtest_files, test_size=test_ratio / (val_ratio + test_ratio), random_state=seed)
    return train_files, val_files, test_files
