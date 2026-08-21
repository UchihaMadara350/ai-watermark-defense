from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_project_structure():
    required = [
        ROOT / "src",
        ROOT / "src" / "watermark",
        ROOT / "tests",
        ROOT / "experiments",
        ROOT / "notebooks",
        ROOT / "scripts",
        ROOT / "data",
    ]

    for path in required:
        assert path.exists(), f"Missing: {path}"


def test_watermark_package():
    assert (
        ROOT / "src" / "watermark" / "__init__.py"
    ).exists()
