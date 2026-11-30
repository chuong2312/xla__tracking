"""Đọc file cấu hình YAML (config.yaml ở thư mục gốc của dự án)."""
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> Any:
    """Đọc YAML (UTF-8) thành dict; mặc định đọc config.yaml ở gốc dự án."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
