import torch
import torch.nn as nn
import torch.nn.functional as F

class KPConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_points=15, radius=0.1):
       
        super(KPConv, self).__init__()
        # Initialisation des points de noyau fixes
        self.kernel_points = self.init_kernel_points(kernel_points, radius)
        # Poids apprenables pour chaque point de noyau
        self.weights = nn.Parameter(torch.randn(kernel_points, in_channels, out_channels))

    def init_kernel_points(self, k, radius):
        # Génération de points aléatoirement distribués
        kernel_points = torch.randn(k, 3)
        # Normalisation pour les placer sur une sphère de rayon donné
        kernel_points = radius * kernel_points / torch.norm(kernel_points, dim=1, keepdim=True)
        return nn.Parameter(kernel_points, requires_grad=False)

    def forward(self, query_pts, support_pts, features):
        B, N, _ = query_pts.shape
        _, M, _ = support_pts.shape
        K = self.kernel_points.shape[0]
        
        # S'assurer que tous les tenseurs sont sur le même device
        device = query_pts.device
        self.kernel_points = self.kernel_points.to(device)
        self.weights = self.weights.to(device)

        # Calcul des distances relatives entre points de requête et de support
        # relative: [B, N, M, 3] - vecteurs de query vers support
        relative = query_pts.unsqueeze(2) - support_pts.unsqueeze(1)
        # Distance euclidienne au carré: [B, N, M]
        dist2 = torch.sum(relative ** 2, dim=-1)

        # Sélection des k plus proches voisins pour chaque point de requête
        # knn: [B, N, 30] - indices des 30 plus proches voisins
        knn = torch.topk(dist2, k=30, dim=-1, largest=False).indices

        # Initialisation du tenseur de sortie sur le bon device
        out = torch.zeros(B, N, self.weights.shape[2], device=device, dtype=query_pts.dtype)

        # Traitement pour chaque échantillon du batch
        for b in range(B):
            # Traitement pour chaque point de requête
            for n in range(N):
                # Indices des voisins pour ce point de requête
                neighbor_idx = knn[b, n]  # [30]
                # Coordonnées des points voisins
                neighbor_pts = support_pts[b, neighbor_idx]  # [30, 3]
                # Caractéristiques des points voisins
                neighbor_feats = features[b, neighbor_idx]  # [30, in_channels]

                # Position relative des voisins par rapport au point de requête
                rel_pos = neighbor_pts - query_pts[b, n].unsqueeze(0)  # [30, 3]
                
                # Calcul des poids pour chaque point de noyau
                weights = self.compute_kernel_weights(rel_pos)  # [30, K]
                
                # Accumulation des contributions de chaque point de noyau
                for k in range(K):
                    # Poids pour le k-ième point de noyau: [30, 1]
                    w_k = weights[:, k].unsqueeze(1)
                    
                    # Application des poids aux caractéristiques: [30, in_channels]
                    weighted_feats = w_k * neighbor_feats
                    
                    # Transformation linéaire avec les poids apprenables
                    # weighted_feats: [30, in_channels], self.weights[k]: [in_channels, out_channels]
                    out_feat = weighted_feats @ self.weights[k]  # [30, out_channels]
                    
                    # Sommation sur la dimension des voisins
                    out[b, n] += out_feat.sum(dim=0)  # [out_channels]

        return out

    def compute_kernel_weights(self, rel_pos):
      
        # S'assurer que les kernel_points sont sur le bon device
        kernel_points = self.kernel_points.to(rel_pos.device)
        
        # Calcul des distances entre positions relatives et points de noyau
        # rel_pos: [30, 3], kernel_points: [K, 3] -> dist: [30, K]
        dist = torch.cdist(rel_pos.unsqueeze(0), 
                          kernel_points.unsqueeze(0)).squeeze(0)
        
        # Application d'une fonction gaussienne pour les poids
        weights = torch.exp(-dist**2 / 0.01)
        
        # Normalisation pour que la somme des poids soit 1 pour chaque voisin
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-6)
        
        return weights

class KPConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
      
        super().__init__()
        self.kpconv = KPConv(in_ch, out_ch)
        # Normalisation par batch sur les caractéristiques
        self.bn = nn.BatchNorm1d(out_ch)

    def forward(self, x, pts):
   
        # Application de la convolution KPConv (même points pour query et support)
        x = self.kpconv(pts, pts, x)
        
        # Normalisation par batch: reshape pour [B*N, out_ch], puis retour à [B, N, out_ch]
        x = self.bn(x.transpose(1, 2)).transpose(1, 2)
        
        # Activation ReLU
        return F.relu(x)

class KPConvSegmentation(nn.Module):
    def __init__(self, in_features=1, num_classes=6):
   
        super().__init__()
        # Pile de blocs KPConv avec augmentation progressive des canaux
        self.block1 = KPConvBlock(in_features, 32)  # 1 -> 32 canaux
        self.block2 = KPConvBlock(32, 64)           # 32 -> 64 canaux  
        self.block3 = KPConvBlock(64, 128)          # 64 -> 128 canaux

        # Tête de classification pour chaque point
        self.head = nn.Sequential(
            nn.Linear(128, 64),           # Réduction de dimension
            nn.ReLU(),                    # Activation
            nn.Linear(64, num_classes)    # Classification finale
        )

    def forward(self, batch):
        # Extraction des caractéristiques et points du batch
        x = batch['features']  # [B, N, 1]
        pts = batch['points']  # [B, N, 3]

        # Passage à travers les blocs KPConv successifs
        x = self.block1(x, pts)  # [B, N, 32]
        x = self.block2(x, pts)  # [B, N, 64] 
        x = self.block3(x, pts)  # [B, N, 128]

        # Classification finale pour chaque point
        out = self.head(x)  # [B, N, num_classes]
        
        return out