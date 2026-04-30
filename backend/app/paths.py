from pathlib import Path

def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]

def resolve_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else repo_root() / p
