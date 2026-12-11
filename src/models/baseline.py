"""Baseline normality model: pretrained-CNN features + PCA + k-NN distance.

Training (one-class - only NORMAL frames are ever used):
  1. appearance features (512-d) of all normal training frames
  2. StandardScaler -> PCA(n) fitted on those frames (removes redundancy,
     speeds up search)
  3. the projected frames form a "memory bank" of normality
Scoring:
  anomaly score of a frame = mean Euclidean distance to its k nearest
  neighbours in the memory bank. A frame that looks (or, with Objective 2,
  moves) like something seen during normal training has a close neighbour ->
  low score; an unfamiliar frame is far from everything -> high score.

Objective 2 extends the SAME model with a second feature block (motion):
  feature_set = "appearance"         : [PCA(appearance)]
  feature_set = "motion"             : [standardised motion]
  feature_set = "appearance_motion"  : [PCA(appearance), w * standardised motion]
Each block is divided by the square root of its total training variance so
both blocks contribute equally to the distance before the motion weight `w`
is applied (otherwise the 64-d appearance block would drown out motion).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

FEATURE_SETS = ("appearance", "motion", "appearance_motion")


class NormalityModel:
    def __init__(self, feature_set: str = "appearance", pca_components: int = 64, knn_k: int = 5,
                 max_memory: int = 20000, motion_weight: float = 1.0, seed: int = 42):
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got '{feature_set}'")
        self.feature_set = feature_set
        self.pca_components = int(pca_components)
        self.k = int(knn_k)
        self.max_memory = int(max_memory)
        self.motion_weight = float(motion_weight)
        self.seed = int(seed)
        self.fitted = False

    @classmethod
    def from_config(cls, cfg: dict, feature_set: str) -> "NormalityModel":
        m = cfg["model"]
        return cls(feature_set, m["pca_components"], m["knn_k"], m["max_memory"],
                   m["motion_weight"], cfg["project"]["seed"])

    @property
    def uses_appearance(self) -> bool:
        return self.feature_set in ("appearance", "appearance_motion")

    @property
    def uses_motion(self) -> bool:
        return self.feature_set in ("motion", "appearance_motion")

    # ------------------------------------------------------------------
    def fit(self, feature_dicts: list[dict]) -> "NormalityModel":
        """feature_dicts: outputs of extract_video_features for NORMAL videos."""
        if not feature_dicts:
            raise ValueError("No training features given")
        if self.uses_appearance:
            A = np.concatenate([f["appearance"] for f in feature_dicts])
            self.app_scaler = StandardScaler().fit(A)
            n = min(self.pca_components, A.shape[0] - 1, A.shape[1])
            self.pca = PCA(n_components=n, random_state=self.seed).fit(self.app_scaler.transform(A))
            self.app_norm = float(np.sqrt(self.pca.explained_variance_.sum())) or 1.0
        if self.uses_motion:
            M = np.concatenate([f["motion"] for f in feature_dicts])
            self.mot_scaler = StandardScaler().fit(M)
            self.mot_norm = float(np.sqrt(M.shape[1]))
        self.fitted = True  # transform() needs the fitted scalers
        Z = self.transform_many(feature_dicts)
        if len(Z) > self.max_memory:  # random but reproducible subsample
            Z = Z[np.random.default_rng(self.seed).choice(len(Z), self.max_memory, replace=False)]
        self.memory = Z.astype(np.float32)
        self.nn = NearestNeighbors(n_neighbors=min(self.k, len(Z))).fit(self.memory)
        self.n_train_frames = sum(len(f["frame_indices"]) for f in feature_dicts)
        return self

    def transform(self, feats: dict) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Model is not fitted")
        blocks = []
        if self.uses_appearance:
            blocks.append(self.pca.transform(self.app_scaler.transform(feats["appearance"])) / self.app_norm)
        if self.uses_motion:
            blocks.append(self.motion_weight * self.mot_scaler.transform(feats["motion"]) / self.mot_norm)
        return np.concatenate(blocks, axis=1).astype(np.float32)

    def transform_many(self, feature_dicts: list[dict]) -> np.ndarray:
        return np.concatenate([self.transform(f) for f in feature_dicts])

    def score(self, feats: dict) -> np.ndarray:
        """Anomaly score per sampled frame (higher = more abnormal)."""
        dist, _ = self.nn.kneighbors(self.transform(feats))
        return dist.mean(axis=1)

    # ------------------------------------------------------------------
    def save(self, path: Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({"model": self, "extra": extra or {}}, fh)

    @staticmethod
    def load(path: Path) -> tuple["NormalityModel", dict]:
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        return obj["model"], obj["extra"]
