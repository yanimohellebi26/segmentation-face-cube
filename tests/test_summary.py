import json

import pytest

from cube_seg.summary import summarize, to_markdown


def _write(folder, seed, accuracy, labels="local", rotation="z"):
    config = {"model": "pointnet", "labels": labels, "rotation": rotation, "seed": seed}
    run = {"config": config, "test": {"accuracy": accuracy, "miou": accuracy / 2}}
    (folder / f"pointnet_{labels}_{rotation}_seed{seed}.json").write_text(json.dumps(run))


def test_mean_and_std_over_seeds(tmp_path):
    for seed, accuracy in enumerate((0.4, 0.5, 0.6)):
        _write(tmp_path, seed, accuracy)
    _write(tmp_path, 0, 0.9, labels="world", rotation="so3")
    (tmp_path / "pointnet_world_so3.json").write_text("{}")  # run sans graine dans le nom : ignoré
    world, local = summarize(tmp_path)
    assert world["labels"] == "world" and world["seeds"] == [0]
    assert local["seeds"] == [0, 1, 2]
    assert local["accuracy"] == pytest.approx(0.5)
    assert local["accuracy_std"] == pytest.approx(0.1)
    table = to_markdown([local])
    assert "50,0 ± 10,0 %" in table and "| 50,0 % |" in table
