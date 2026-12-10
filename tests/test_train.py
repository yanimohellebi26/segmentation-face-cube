import json

from cube_seg.train import main


def test_training_smoke_run_writes_results(tmp_path):
    result = main(
        [
            "--model", "pointnet", "--train-cubes", "8", "--val-cubes", "4", "--test-cubes", "4",
            "--points", "64", "--points-per-face", "20", "--epochs", "2", "--batch-size", "4",
            "--device", "cpu", "--threads", "1",
            "--results-dir", str(tmp_path / "results"), "--runs-dir", str(tmp_path / "runs"),
        ]
    )
    saved = json.loads((tmp_path / "results" / "pointnet_world_so3.json").read_text())
    assert (tmp_path / "runs" / "pointnet_world_so3.pt").exists()
    assert saved["test"]["accuracy"] == result["test"]["accuracy"]
    assert 0.0 <= saved["test"]["accuracy"] <= 1.0
    assert len(saved["history"]) == 2
    assert sum(map(sum, saved["test"]["confusion"])) == 4 * 64
