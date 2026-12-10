import numpy as np
import pytest

from cube_seg.generator import (
    FACE_NORMALS,
    NUM_CLASSES,
    face_labels,
    generate_cube,
    load_txt,
    random_rotation,
    save_txt,
)

# Rotation de 90° autour de Z : une des 24 symétries du cube.
QUARTER_TURN_Z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


@pytest.mark.parametrize("mode", ["none", "z", "so3"])
def test_rotation_is_orthonormal(mode):
    rng = np.random.default_rng(0)
    for _ in range(20):
        r = random_rotation(rng, mode)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(r) == pytest.approx(1.0)


def test_cube_shapes_labels_and_reproducibility():
    pts, lab = generate_cube(np.random.default_rng(1), points_per_face=50)
    assert pts.dtype == np.float32 and lab.dtype == np.int64
    assert pts.shape == (len(lab), 3)
    assert len(lab) % NUM_CLASSES == 0  # même nombre de points par face
    assert lab.min() >= 0 and lab.max() < NUM_CLASSES
    pts2, lab2 = generate_cube(np.random.default_rng(1), points_per_face=50)
    np.testing.assert_array_equal(pts, pts2)
    np.testing.assert_array_equal(lab, lab2)


def test_points_lie_on_their_face_without_rotation():
    pts, lab = generate_cube(
        np.random.default_rng(2), points_per_face=200, noise=0.0, rotation="none", labels="local"
    )
    # Sans bruit ni rotation, la coordonnée le long de la normale vaut le demi-côté,
    # et aucune coordonnée ne le dépasse.
    along_normal = np.einsum("ij,ij->i", pts, FACE_NORMALS[lab])
    half_side = along_normal.max()
    np.testing.assert_allclose(along_normal, half_side, atol=1e-5)
    assert np.abs(pts).max() <= half_side + 1e-5


def test_world_labels_equal_local_labels_without_rotation():
    np.testing.assert_array_equal(face_labels(np.eye(3), "world"), np.arange(NUM_CLASSES))


def test_world_labels_follow_the_rotated_normal():
    rng = np.random.default_rng(3)
    for _ in range(50):
        r = random_rotation(rng, "so3")
        labels = face_labels(r, "world")
        rotated = FACE_NORMALS @ r.T
        for face, label in enumerate(labels):
            # L'axe retenu est celui qui maximise le produit scalaire avec la normale tournée.
            assert rotated[face] @ FACE_NORMALS[label] == pytest.approx(np.abs(rotated[face]).max())


def _face_permutation(sym: np.ndarray) -> np.ndarray:
    """sigma telle que sym @ n_i = n_sigma(i)."""
    return np.argmax((FACE_NORMALS @ sym.T) @ FACE_NORMALS.T, axis=1)


def test_local_labels_are_ambiguous_but_world_labels_are_not():
    """R et R·S (S symétrie du cube) placent les mêmes faces physiques aux mêmes endroits.

    La face i du cube tourné par R·S occupe la place de la face sigma(i) du cube
    tourné par R : un bon étiquetage doit leur donner la même étiquette.
    """
    sigma = _face_permutation(QUARTER_TURN_Z)
    assert not np.array_equal(sigma, np.arange(NUM_CLASSES))
    rng = np.random.default_rng(4)
    for _ in range(50):
        r = random_rotation(rng, "so3")
        world_r, world_rs = face_labels(r, "world"), face_labels(r @ QUARTER_TURN_Z, "world")
        np.testing.assert_array_equal(world_rs, world_r[sigma])
        local_r, local_rs = face_labels(r, "local"), face_labels(r @ QUARTER_TURN_Z, "local")
        assert not np.array_equal(local_rs, local_r[sigma])


def test_txt_round_trip(tmp_path):
    pts, lab = generate_cube(np.random.default_rng(5), points_per_face=10)
    save_txt(tmp_path / "cube.txt", pts, lab)
    pts2, lab2 = load_txt(tmp_path / "cube.txt")
    np.testing.assert_allclose(pts, pts2, atol=1e-6)
    np.testing.assert_array_equal(lab, lab2)
