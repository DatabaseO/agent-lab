from pathlib import Path
from typing import Iterable, Tuple
SUPPORTED = {'.md', '.txt', '.py', '.json', '.yaml', '.yml'}

def iter_documents(source_dir: Path) -> Iterable[Tuple[Path, str]]:
    for path in source_dir.rglob('*'):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            yield path, path.read_text(encoding='utf-8', errors='ignore')
