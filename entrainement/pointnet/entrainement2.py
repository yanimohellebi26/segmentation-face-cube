import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import time
import pickle
from datetime import datetime

# ===== DATASET AVEC TAILLE FIXE =====

class FixedSizeCubeDataset(Dataset):
    """
    Dataset avec taille fixe pour éviter les erreurs de DataLoader
    """
    def __init__(self, root_dir=None, file_list=None, transform=None, 
                 target_points=2000, compute_global_stats=True, stats_cache_file=None):
        
        # Initialisation des fichiers
        if file_list is not None:
            self.files = file_list
        elif root_dir:
            self.files = [os.path.join(root_dir, f) for f in os.listdir(root_dir) if f.endswith('.txt')]
        else:
            raise ValueError("Spécifiez soit 'root_dir' soit 'file_list'")

        self.transform = transform
        self.target_points = target_points
        self.stats_cache_file = stats_cache_file or f"{root_dir or 'dataset'}_stats.pkl"
        
        # Calcul ou chargement des statistiques globales
        if compute_global_stats:
            self.global_stats = self._compute_or_load_global_stats()
        else:
            self.global_stats = None
            
        print(f"📊 Dataset initialisé: {len(self.files)} cubes, {self.target_points} points/cube")

    def _compute_or_load_global_stats(self):
        """
        Calcule ou charge les statistiques globales du dataset
        """
        # Tentative de chargement du cache
        if os.path.exists(self.stats_cache_file):
            try:
                with open(self.stats_cache_file, 'rb') as f:
                    cached_stats = pickle.load(f)
                print("✅ Statistiques globales chargées depuis le cache")
                return cached_stats
            except:
                print("⚠️  Erreur de lecture du cache, recalcul en cours...")

        print("🔄 Calcul des statistiques globales du dataset...")
        
        all_points = []
        all_labels = []
        class_counts = np.zeros(6)
        
        # Parcours de tous les fichiers avec barre de progression
        for file_path in tqdm(self.files[:50], desc="Analyse des cubes"):  # Échantillon pour stats
            try:
                data = np.loadtxt(file_path)
                points = data[:, :3]
                labels = data[:, 3].astype(int)
                
                all_points.append(points)
                all_labels.extend(labels)
                
                # Comptage des classes
                unique, counts = np.unique(labels, return_counts=True)
                for label, count in zip(unique, counts):
                    if 0 <= label < 6:
                        class_counts[label] += count
                        
            except Exception as e:
                print(f"⚠️  Erreur lecture {file_path}: {e}")
                continue
        
        if not all_points:
            print("❌ Aucun fichier valide trouvé")
            return None
            
        # Concaténation de tous les points
        all_points = np.vstack(all_points)
        all_labels = np.array(all_labels)
        
        # Calcul des statistiques
        global_mean = np.mean(all_points, axis=0)
        global_std = np.std(all_points, axis=0)
        global_min = np.min(all_points, axis=0)
        global_max = np.max(all_points, axis=0)
        global_range = np.max(np.abs(all_points))
        
        # Analyse de l'équilibre des classes
        total_points = len(all_labels)
        class_proportions = class_counts / total_points
        
        # Éviter division par zéro et classes vides
        class_proportions = np.where(class_proportions == 0, 1e-6, class_proportions)
        class_weights = 1.0 / class_proportions
        class_weights = class_weights / np.sum(class_weights) * 6  # Normalisation
        
        # Statistiques complètes
        stats = {
            'mean': global_mean,
            'std': global_std,
            'min': global_min,
            'max': global_max,
            'range': global_range,
            'total_points': total_points,
            'total_cubes': len(self.files),
            'class_counts': class_counts,
            'class_proportions': class_proportions,
            'class_weights': class_weights,
            'avg_points_per_cube': total_points / min(50, len(self.files))
        }
        
        # Sauvegarde du cache
        try:
            with open(self.stats_cache_file, 'wb') as f:
                pickle.dump(stats, f)
            print(f"💾 Statistiques sauvegardées dans {self.stats_cache_file}")
        except Exception as e:
            print(f"⚠️  Erreur sauvegarde cache: {e}")
        
        # Affichage des informations importantes
        self._print_dataset_analysis(stats)
        
        return stats

    def _print_dataset_analysis(self, stats):
        """
        Affiche une analyse détaillée du dataset
        """
        print("\n📊 ANALYSE DU DATASET:")
        print(f"  • Total: {stats['total_cubes']:,} cubes")
        print(f"  • Plage globale: {stats['range']:.3f}")
        
        print("\n🎯 ÉQUILIBRE DES CLASSES:")
        face_names = ['Face +X', 'Face -X', 'Face +Y', 'Face -Y', 'Face +Z', 'Face -Z']
        
        for i, (name, prop, count) in enumerate(zip(face_names, stats['class_proportions'], stats['class_counts'])):
            print(f"  • {name}: {prop:.1%} ({int(count):,} points)")
        
        # Détection de déséquilibre
        max_prop, min_prop = np.max(stats['class_proportions']), np.min(stats['class_proportions'])
        imbalance_ratio = max_prop / min_prop if min_prop > 0 else 1.0
        
        if imbalance_ratio > 1.5:
            print(f"\n⚠️  DÉSÉQUILIBRE DÉTECTÉ: Ratio {imbalance_ratio:.2f}")
            print(f"   Poids suggérés: {stats['class_weights'].round(3)}")
        else:
            print(f"\n✅ Bon équilibre: Ratio {imbalance_ratio:.2f}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]
        
        try:
            data = np.loadtxt(file_path)
        except Exception as e:
            print(f"⚠️  Erreur lecture {file_path}: {e}")
            return self.__getitem__(0)
        
        points = data[:, :3].astype(np.float32)
        labels = data[:, 3].astype(int)
        
        # ÉCHANTILLONNAGE FIXE À TARGET_POINTS
        if len(points) > self.target_points:
            # Sous-échantillonnage aléatoire
            indices = np.random.choice(len(points), self.target_points, replace=False)
            points = points[indices]
            labels = labels[indices]
        elif len(points) < self.target_points:
            # Sur-échantillonnage avec répétition
            indices = np.random.choice(len(points), self.target_points, replace=True)
            points = points[indices]
            labels = labels[indices]
        
        # Normalisation globale cohérente
        if self.global_stats is not None and self.global_stats['range'] > 0:
            points = points / self.global_stats['range']
        else:
            max_range = np.max(np.abs(points))
            if max_range > 0:
                points = points / max_range

        # Application des transformations
        if self.transform:
            points = self.transform(points)

        return torch.tensor(points, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)

    def get_class_weights(self):
        """
        Retourne les poids de classe pour la loss function
        """
        if self.global_stats and 'class_weights' in self.global_stats:
            return torch.tensor(self.global_stats['class_weights'], dtype=torch.float32)
        else:
            return torch.ones(6, dtype=torch.float32)

# ===== AUGMENTATION STABLE =====

class StableDataAugmentation:
    """
    Augmentation de données stable qui préserve le nombre de points
    """
    def __init__(self, noise_std=0.01):
        self.noise_std = noise_std

    def __call__(self, points):
        augmented_points = points.copy()
        
        # Bruit léger seulement 30% du temps
        if np.random.random() > 0.7:
            noise = np.random.normal(0, self.noise_std, points.shape)
            augmented_points += noise
        
        return augmented_points

# ===== ARCHITECTURE POINTNET ÉQUILIBRÉE =====

class BalancedTNet(nn.Module):
    """
    TNet avec régularisation modérée
    """
    def __init__(self, k=3, dropout_rate=0.2):
        super(BalancedTNet, self).__init__()
        self.k = k
        self.conv1 = nn.Conv1d(k, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)
        
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        batchsize = x.size(0)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2)[0]

        x = F.relu(self.bn4(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)

        iden = torch.eye(self.k, device=x.device).view(1, self.k * self.k).repeat(batchsize, 1)
        x = x + iden
        return x.view(-1, self.k, self.k)

class BalancedPointNetSeg(nn.Module):
    """
    PointNet avec équilibre entre complexité et régularisation
    """
    def __init__(self, num_classes=6, dropout_rate=0.2):
        super(BalancedPointNetSeg, self).__init__()
        self.input_transform = BalancedTNet(k=3, dropout_rate=dropout_rate)

        # Feature extraction
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)

        # Classification head
        self.fcn1 = nn.Conv1d(1088, 512, 1)  # 64 + 1024 = 1088
        self.fcn2 = nn.Conv1d(512, 256, 1)
        self.fcn3 = nn.Conv1d(256, 128, 1)
        self.fcn4 = nn.Conv1d(128, num_classes, 1)

        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)
        self.bn6 = nn.BatchNorm1d(128)
        
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        B, N, _ = x.size()
        x = x.transpose(2, 1)
        
        # Transformation spatiale
        trans = self.input_transform(x)
        x = x.transpose(2, 1)
        x = torch.bmm(x, trans).transpose(2, 1)

        # Feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        point_features = x
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        
        # Global feature
        global_feature = torch.max(x, 2, keepdim=True)[0].repeat(1, 1, N)

        # Concaténation
        x = torch.cat([point_features, global_feature], 1)
        
        # Classification
        x = F.relu(self.bn4(self.fcn1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn5(self.fcn2(x)))
        x = F.relu(self.bn6(self.fcn3(x)))
        x = self.fcn4(x)

        return x.transpose(2, 1)

# ===== CONFIGURATION FINALE =====

class FinalTrainingConfig:
    """
    Configuration finale optimisée
    """
    def __init__(self):
        # Données
        self.data_dir = 'data/cubes_improved/'
        self.target_points = 2000
        self.batch_size = 16
        
        # Modèle
        self.num_classes = 6
        self.dropout_rate = 0.2
        
        # Optimisation
        self.learning_rate = 0.001
        self.weight_decay = 5e-5
        self.num_epochs = 300
        
        # Early stopping
        self.patience = 35
        self.scheduler_patience = 15
        self.scheduler_factor = 0.7
        self.min_lr = 1e-6
        
        # Sauvegarde
        self.save_dir = "model/"
        self.model_name = f"final_pointnet_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pth"
        self.print_every = 5

# ===== CRÉATION DES DATASETS =====

def create_final_datasets(data_dir, target_points=2000, test_size=0.15, val_size=0.15):
    """
    Crée les datasets finaux avec vérifications
    """
    if not os.path.exists(data_dir):
        print(f"❌ Dossier {data_dir} introuvable")
        print("💡 Utilisez d'abord le générateur Python pour créer les cubes")
        return None, None, None
    
    # Liste de tous les fichiers
    all_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.txt')]
    
    if len(all_files) == 0:
        print(f"❌ Aucun fichier .txt trouvé dans {data_dir}")
        return None, None, None
    
    print(f"📂 {len(all_files)} fichiers trouvés")
    
    # Split train/test
    train_val_files, test_files = train_test_split(all_files, test_size=test_size, random_state=42)
    train_files, val_files = train_test_split(train_val_files, 
                                            test_size=val_size/(1-test_size), 
                                            random_state=42)
    
    print(f"📊 Split: {len(train_files)} train, {len(val_files)} val, {len(test_files)} test")
    print(f"🎯 Taille fixe: {target_points} points par cube")
    
    # Augmentation stable
    stable_augment = StableDataAugmentation(noise_std=0.01)
    
    # Datasets
    train_dataset = FixedSizeCubeDataset(
        file_list=train_files, 
        transform=stable_augment,
        target_points=target_points,
        compute_global_stats=True,
        stats_cache_file=f"{data_dir.rstrip('/')}_stats.pkl"
    )
    
    val_dataset = FixedSizeCubeDataset(
        file_list=val_files,
        transform=None,
        target_points=target_points,
        compute_global_stats=False
    )
    
    test_dataset = FixedSizeCubeDataset(
        file_list=test_files,
        transform=None,
        target_points=target_points,
        compute_global_stats=False
    )
    
    # Copie des statistiques globales
    if train_dataset.global_stats:
        val_dataset.global_stats = train_dataset.global_stats
        test_dataset.global_stats = train_dataset.global_stats
    
    return train_dataset, val_dataset, test_dataset

# ===== FONCTION D'ENTRAÎNEMENT FINALE =====

def train_final():
    """
    Fonction d'entraînement finale optimisée
    """
    config = FinalTrainingConfig()
    
    print("🎯 ENTRAÎNEMENT POINTNET FINAL")
    print("Version optimisée avec équilibre performance/régularisation")
    print("=" * 60)
    
    # ===== PRÉPARATION DES DONNÉES =====
    print("\n📂 Préparation des données...")
    
    datasets = create_final_datasets(
        config.data_dir, 
        target_points=config.target_points,
        test_size=0.15, 
        val_size=0.15
    )
    
    if datasets[0] is None:
        print("❌ Impossible de créer les datasets")
        return None
    
    train_dataset, val_dataset, test_dataset = datasets
    
    # DataLoaders avec gestion d'erreur
    try:
        train_loader = DataLoader(
            train_dataset, 
            batch_size=config.batch_size,
            shuffle=True, 
            num_workers=0,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset, 
            batch_size=config.batch_size,
            shuffle=False, 
            num_workers=0,
            pin_memory=True
        )
        
        test_loader = DataLoader(
            test_dataset, 
            batch_size=config.batch_size,
            shuffle=False, 
            num_workers=0,
            pin_memory=True
        )
        
        print("✅ DataLoaders créés avec succès")
        
    except Exception as e:
        print(f"❌ Erreur création DataLoaders: {e}")
        return None
    
    # ===== MODÈLE ET OPTIMISATION =====
    print("\n🧠 Initialisation du modèle...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Device: {device}")
    
    # Modèle équilibré
    model = BalancedPointNetSeg(
        num_classes=config.num_classes, 
        dropout_rate=config.dropout_rate
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📊 Paramètres entraînables: {num_params:,}")
    
    # Loss avec poids de classe
    class_weights = train_dataset.get_class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    print(f"⚖️  Poids de classe: {class_weights.cpu().numpy().round(3)}")
    
    # Optimiseur
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    
    # Scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='max',
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
        verbose=False,
        min_lr=config.min_lr
    )
    
    # ===== BOUCLE D'ENTRAÎNEMENT =====
    print("\n🚀 Début de l'entraînement...")
    
    os.makedirs(config.save_dir, exist_ok=True)
    save_path = os.path.join(config.save_dir, config.model_name)
    
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [],
        'learning_rates': []
    }
    
    start_time = time.time()
    
    try:
        for epoch in range(config.num_epochs):
            # ===== ENTRAÎNEMENT =====
            model.train()
            train_loss_total = 0.0
            train_correct = 0
            train_total = 0
            
            train_pbar = tqdm(train_loader, desc=f"[Train] Époque {epoch+1}/{config.num_epochs}")
            
            for batch_idx, (points, labels) in enumerate(train_pbar):
                points, labels = points.to(device), labels.to(device)
                
                optimizer.zero_grad()
                outputs = model(points)
                
                loss = criterion(outputs.reshape(-1, config.num_classes), labels.reshape(-1))
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                
                optimizer.step()
                
                train_loss_total += loss.item()
                preds = outputs.argmax(dim=2)
                train_correct += (preds == labels).sum().item()
                train_total += labels.numel()
                
                if batch_idx % 10 == 0:
                    current_acc = train_correct / train_total if train_total > 0 else 0
                    train_pbar.set_postfix({
                        'Loss': f'{loss.item():.4f}',
                        'Acc': f'{current_acc*100:.2f}%'
                    })
            
            train_loss = train_loss_total / len(train_loader)
            train_acc = train_correct / train_total
            
            # ===== VALIDATION =====
            model.eval()
            val_loss_total = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for points, labels in tqdm(val_loader, desc="[Validation]", leave=False):
                    points, labels = points.to(device), labels.to(device)
                    outputs = model(points)
                    
                    val_loss = criterion(outputs.reshape(-1, config.num_classes), labels.reshape(-1))
                    val_loss_total += val_loss.item()
                    
                    val_preds = outputs.argmax(dim=2)
                    val_correct += (val_preds == labels).sum().item()
                    val_total += labels.numel()
            
            val_loss = val_loss_total / len(val_loader)
            val_acc = val_correct / val_total
            
            # ===== MISE À JOUR =====
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)
            history['learning_rates'].append(optimizer.param_groups[0]['lr'])
            
            scheduler.step(val_acc)
            
            # ===== AFFICHAGE =====
            if (epoch + 1) % config.print_every == 0 or epoch == 0:
                print(f"\n📊 Époque {epoch+1}/{config.num_epochs}")
                print(f"   Train: Loss={train_loss:.4f}, Acc={train_acc*100:.2f}%")
                print(f"   Val:   Loss={val_loss:.4f}, Acc={val_acc*100:.2f}%")
                print(f"   LR: {optimizer.param_groups[0]['lr']:.6f}")
                print(f"   Écart: {(train_acc - val_acc)*100:.2f} points")
            
            # ===== SAUVEGARDE =====
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch + 1
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_acc': best_val_acc,
                    'config': config.__dict__,
                    'history': history
                }, save_path)
                patience_counter = 0
                print(f"✅ Nouveau meilleur modèle: {val_acc*100:.2f}%")
            else:
                patience_counter += 1
                
            if patience_counter >= config.patience:
                print(f"\n⏹ Early stopping après {config.patience} époques")
                break
                
    except KeyboardInterrupt:
        print("\n⚠️ Entraînement interrompu par l'utilisateur")
    except Exception as e:
        print(f"\n❌ Erreur pendant l'entraînement: {e}")
        import traceback
        traceback.print_exc()
    
    # ===== ÉVALUATION FINALE =====
    training_time = time.time() - start_time
    print(f"\n🏁 Entraînement terminé en {training_time/60:.1f} minutes")
    print(f"🏆 Meilleure validation accuracy: {best_val_acc*100:.2f}% (époque {best_epoch})")
    
    # Test final
    if os.path.exists(save_path):
        try:
            checkpoint = torch.load(save_path)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            
            test_correct = 0
            test_total = 0
            test_loss_total = 0.0
            
            print("\n🧪 Évaluation sur le test set...")
            with torch.no_grad():
                for points, labels in tqdm(test_loader, desc="[Test]", leave=False):
                    points, labels = points.to(device), labels.to(device)
                    outputs = model(points)
                    
                    test_loss = criterion(outputs.reshape(-1, config.num_classes), labels.reshape(-1))
                    test_loss_total += test_loss.item()
                    
                    test_preds = outputs.argmax(dim=2)
                    test_correct += (test_preds == labels).sum().item()
                    test_total += labels.numel()
            
            test_acc = test_correct / test_total
            test_loss = test_loss_total / len(test_loader)
            
            print(f"\n🎯 RÉSULTATS FINAUX:")
            print(f"   Test Loss: {test_loss:.4f}")
            print(f"   Test Accuracy: {test_acc*100:.2f}%")
            print(f"   Vs baseline original (41.31%): {(test_acc - 0.4131)*100:+.2f} points")
            print(f"   Vs version sur-régularisée (19.17%): {(test_acc - 0.1917)*100:+.2f} points")
            
            # Sauvegarde des courbes
            plot_final_curves(history, config.save_dir)
            
            return model, history, config
            
        except Exception as e:
            print(f"❌ Erreur lors du test final: {e}")
    
    return None

def plot_final_curves(history, save_dir):
    """
    Visualise les courbes d'entraînement finales
    """
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        # Loss
        axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', alpha=0.8)
        axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', alpha=0.8)
        axes[0, 0].set_title('Loss Evolution')
        axes[0, 0].set_xlabel('Époque')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[0, 1].plot(epochs, [acc*100 for acc in history['train_acc']], 'b-', label='Train Acc', alpha=0.8)
        axes[0, 1].plot(epochs, [acc*100 for acc in history['val_acc']], 'r-', label='Val Acc', alpha=0.8)
        axes[0, 1].set_title('Accuracy Evolution')
        axes[0, 1].set_xlabel('Époque')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Learning Rate
        axes[1, 0].plot(epochs, history['learning_rates'], 'g-', alpha=0.8)
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].set_xlabel('Époque')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Gap Train-Val (monitoring overfitting)
        acc_gap = [(train - val)*100 for train, val in zip(history['train_acc'], history['val_acc'])]
        axes[1, 1].plot(epochs, acc_gap, 'purple', alpha=0.8)
        axes[1, 1].axhline(y=5, color='red', linestyle='--', alpha=0.5, label='Seuil overfitting (5%)')
        axes[1, 1].axhline(y=10, color='orange', linestyle='--', alpha=0.5, label='Seuil acceptable (10%)')
        axes[1, 1].set_title('Overfitting Monitor (Train - Val Acc)')
        axes[1, 1].set_xlabel('Époque')
        axes[1, 1].set_ylabel('Écart Accuracy (%)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Sauvegarde
        save_path = os.path.join(save_dir, f"final_training_curves_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📈 Courbes sauvegardées: {save_path}")
        
        plt.show()
        
    except Exception as e:
        print(f"⚠️ Erreur lors de la création des graphiques: {e}")

# ===== FONCTION DE TEST RAPIDE =====

def quick_test():
    """
    Test rapide pour valider le pipeline complet
    """
    print("🧪 TEST RAPIDE DU PIPELINE FINAL")
    print("=" * 40)
    
    config = FinalTrainingConfig()
    
    try:
        # Test de chargement des données
        datasets = create_final_datasets(config.data_dir, target_points=100)  # Petit échantillon
        if datasets[0] is None:
            return False
        
        train_ds, val_ds, test_ds = datasets
        
        # Test DataLoader
        print("🔄 Test du DataLoader...")
        train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0)
        
        # Test de chargement d'un batch
        print("📦 Test de chargement d'un batch...")
        points, labels = next(iter(train_loader))
        print(f"✅ Batch chargé: points {points.shape}, labels {labels.shape}")
        
        # Test du modèle
        print("🧠 Test du modèle...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = BalancedPointNetSeg().to(device)
        
        points = points.to(device)
        labels = labels.to(device)
        
        # Forward pass
        with torch.no_grad():
            outputs = model(points)
            print(f"✅ Forward pass réussi: output {outputs.shape}")
        
        # Test de la loss
        criterion = nn.CrossEntropyLoss()
        loss = criterion(outputs.reshape(-1, 6), labels.reshape(-1))
        print(f"✅ Loss calculée: {loss.item():.4f}")
        
        print("\n🎉 TOUS LES TESTS RÉUSSIS!")
        print("💡 Le pipeline est prêt pour l'entraînement complet")
        return True
        
    except Exception as e:
        print(f"❌ ERREUR DANS LE TEST: {e}")
        import traceback
        traceback.print_exc()
        return False

# ===== FONCTION D'ANALYSE POST-ENTRAÎNEMENT =====

def analyze_final_results(model_path, test_loader, device):
    """
    Analyse détaillée des résultats finaux
    """
    try:
        # Chargement du modèle
        checkpoint = torch.load(model_path)
        model = BalancedPointNetSeg().to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        print("🔍 ANALYSE DÉTAILLÉE DES RÉSULTATS FINAUX")
        print("=" * 50)
        
        # Collecte des prédictions
        all_preds = []
        all_labels = []
        class_correct = np.zeros(6)
        class_total = np.zeros(6)
        
        with torch.no_grad():
            for points, labels in tqdm(test_loader, desc="Analyse"):
                points, labels = points.to(device), labels.to(device)
                outputs = model(points)
                preds = outputs.argmax(dim=2)
                
                # Aplatir les tenseurs
                preds_flat = preds.view(-1).cpu().numpy()
                labels_flat = labels.view(-1).cpu().numpy()
                
                all_preds.extend(preds_flat)
                all_labels.extend(labels_flat)
                
                # Comptage par classe
                for label in range(6):
                    mask = labels_flat == label
                    class_total[label] += mask.sum()
                    class_correct[label] += (preds_flat[mask] == label).sum()
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        # Métriques par classe
        print("\n📊 PERFORMANCE PAR CLASSE:")
        face_names = ['Face +X', 'Face -X', 'Face +Y', 'Face -Y', 'Face +Z', 'Face -Z']
        
        total_accuracy = 0
        for i, name in enumerate(face_names):
            if class_total[i] > 0:
                acc = class_correct[i] / class_total[i] * 100
                total_accuracy += acc
                print(f"  • {name}: {acc:.2f}% ({int(class_correct[i])}/{int(class_total[i])})")
            else:
                print(f"  • {name}: N/A (pas d'échantillons)")
        
        print(f"\n🎯 ACCURACY GLOBALE: {total_accuracy/6:.2f}%")
        
        # Matrice de confusion
        from sklearn.metrics import confusion_matrix, classification_report
        
        cm = confusion_matrix(all_labels, all_preds)
        
        print("\n📋 RAPPORT DE CLASSIFICATION:")
        print(classification_report(all_labels, all_preds, target_names=face_names, zero_division=0))
        
        # Visualisation de la matrice de confusion
        plt.figure(figsize=(10, 8))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Matrice de Confusion - Résultats Finaux')
        plt.colorbar()
        
        tick_marks = np.arange(len(face_names))
        plt.xticks(tick_marks, face_names, rotation=45)
        plt.yticks(tick_marks, face_names)
        
        # Ajout des valeurs
        thresh = cm.max() / 2.
        for i, j in np.ndindex(cm.shape):
            plt.text(j, i, format(cm[i, j], 'd'),
                    horizontalalignment="center",
                    color="white" if cm[i, j] > thresh else "black")
        
        plt.ylabel('Vraie Classe')
        plt.xlabel('Classe Prédite')
        plt.tight_layout()
        plt.show()
        
        return all_preds, all_labels, cm
        
    except Exception as e:
        print(f"❌ Erreur lors de l'analyse: {e}")
        return None, None, None

# ===== FONCTION PRINCIPALE AVEC MENU =====

def main():
    """
    Fonction principale avec menu interactif
    """
    print("🎯 SCRIPT D'ENTRAÎNEMENT POINTNET FINAL")
    print("Version optimisée et équilibrée")
    print("=" * 50)
    
    print("\n🔧 Options disponibles:")
    print("1. 🧪 Test rapide du pipeline")
    print("2. 🚀 Entraînement complet")
    print("3. 📊 Analyse d'un modèle existant")
    print("4. ❌ Quitter")
    
    while True:
        try:
            choice = input("\n👉 Votre choix (1-4): ").strip()
            
            if choice == "1":
                print("\n🧪 Lancement du test rapide...")
                success = quick_test()
                if success:
                    print("\n✅ Pipeline validé! Vous pouvez maintenant choisir l'option 2")
                else:
                    print("\n❌ Problème détecté. Vérifiez vos données et réessayez")
                    
            elif choice == "2":
                print("\n🚀 Lancement de l'entraînement complet...")
                result = train_final()
                if result:
                    model, history, config = result
                    print(f"\n✅ Entraînement terminé! Modèle sauvé dans {config.save_dir}")
                    
                    # Proposer l'analyse
                    analyze = input("\n🔍 Voulez-vous analyser les résultats? (o/n): ").strip().lower()
                    if analyze == 'o':
                        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                        test_ds = create_final_datasets(config.data_dir)[2]
                        if test_ds:
                            test_loader = DataLoader(test_ds, batch_size=config.batch_size, num_workers=0)
                            model_path = os.path.join(config.save_dir, config.model_name)
                            analyze_final_results(model_path, test_loader, device)
                else:
                    print("\n❌ Entraînement échoué")
                    
            elif choice == "3":
                print("\n📊 Analyse d'un modèle existant...")
                model_dir = input("Dossier des modèles (défaut: model/): ").strip() or "model/"
                
                if os.path.exists(model_dir):
                    model_files = [f for f in os.listdir(model_dir) if f.endswith('.pth')]
                    if model_files:
                        print("Modèles disponibles:")
                        for i, f in enumerate(model_files):
                            print(f"  {i+1}. {f}")
                        
                        try:
                            idx = int(input("Choisissez un modèle (numéro): ")) - 1
                            if 0 <= idx < len(model_files):
                                model_path = os.path.join(model_dir, model_files[idx])
                                
                                # Créer test loader
                                config = FinalTrainingConfig()
                                test_ds = create_final_datasets(config.data_dir)[2]
                                if test_ds:
                                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                                    test_loader = DataLoader(test_ds, batch_size=config.batch_size, num_workers=0)
                                    analyze_final_results(model_path, test_loader, device)
                                else:
                                    print("❌ Impossible de charger les données de test")
                            else:
                                print("❌ Numéro invalide")
                        except ValueError:
                            print("❌ Veuillez entrer un numéro valide")
                    else:
                        print("❌ Aucun modèle trouvé dans le dossier")
                else:
                    print("❌ Dossier inexistant")
                    
            elif choice == "4":
                print("\n👋 Au revoir!")
                break
                
            else:
                print("❌ Choix invalide. Veuillez choisir entre 1, 2, 3 ou 4")
                
        except KeyboardInterrupt:
            print("\n\n👋 Interruption par l'utilisateur. Au revoir!")
            break
        except Exception as e:
            print(f"\n❌ Erreur inattendue: {e}")

# ===== EXÉCUTION =====

if __name__ == "__main__":
    # Informations système
    print("🔧 INFORMATIONS SYSTÈME:")
    print(f"  • PyTorch version: {torch.__version__}")
    print(f"  • CUDA disponible: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  • GPU: {torch.cuda.get_device_name(0)}")
        print(f"  • Mémoire GPU: {torch.cuda.get_device_properties(0).total_memory // 1024**3} GB")
    
    # Lancement du menu principal
    main()