"""Unit tests for config module."""
import sys
from pathlib import Path

# Ensure the repo root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_config_imports():
    """Config module should import without errors."""
    import config as cfg
    assert cfg.SR == 16_000
    assert cfg.N_MELS == 128
    assert cfg.SEED == 42
    assert cfg.DURATION == 4.0


def test_config_paths_are_path_objects():
    """All path constants should be Path objects."""
    import config as cfg
    assert isinstance(cfg.REPO_ROOT, Path)
    assert isinstance(cfg.DATA_ROOT, Path)
    assert isinstance(cfg.MODELS_DIR, Path)


def test_output_dirs_created():
    """Output directories should be auto-created on import."""
    import config as cfg
    assert cfg.MODELS_DIR.exists()
    assert cfg.GRAPHS_DIR.exists()
    assert cfg.CONFUSION_DIR.exists()
