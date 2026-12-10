"""Segmentation des faces de cubes 3D synthétiques (PointNet et KPConv simplifié)."""

from cube_seg.generator import FACE_NAMES, NUM_CLASSES, generate_cube

__all__ = ["FACE_NAMES", "NUM_CLASSES", "generate_cube"]
