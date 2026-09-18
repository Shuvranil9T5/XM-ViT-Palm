from pathlib import Path
import yaml

def load_config(path: str = "config/config.yaml") -> dict:
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Configuration file not found: {path_obj}")
    with path_obj.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)
