"""Compatibility entry point. See python -m scripts.predict --help."""
from scripts.predict import main
from ai.config import PROJECT_ROOT

if __name__ == "__main__":
    main(default_source=PROJECT_ROOT / "test_images/phong_01.jpg", default_confidence=0.20, default_imgsz=640)
