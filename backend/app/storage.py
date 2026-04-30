import json
from pathlib import Path
from typing import List, Optional
from .schemas import Task, RunRecord


def resolve_repo_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    # backend/app/storage.py -> repo root
    return Path(__file__).resolve().parents[2] / path


def load_tasks(tasks_file: str) -> List[Task]:
    path = resolve_repo_path(tasks_file)
    if not path.exists():
        return []

    tasks: List[Task] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                tasks.append(Task.model_validate_json(line))
    return tasks


def find_task(tasks_file: str, task_id: str) -> Optional[Task]:
    for task in load_tasks(tasks_file):
        if task.task_id == task_id:
            return task
    return None


def save_run(runs_dir: str, record: RunRecord) -> Path:
    path = resolve_repo_path(runs_dir)
    path.mkdir(parents=True, exist_ok=True)
    file_path = path / f"{record.run_id}.json"
    file_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    return file_path


def list_runs(runs_dir: str) -> List[RunRecord]:
    path = resolve_repo_path(runs_dir)
    if not path.exists():
        return []

    records: List[RunRecord] = []
    for item in sorted(path.glob("*.json"), reverse=True):
        try:
            records.append(RunRecord.model_validate_json(item.read_text(encoding="utf-8")))
        except Exception:
            continue
    return records
