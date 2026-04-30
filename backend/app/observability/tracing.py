from pathlib import Path
import json
from datetime import datetime, timezone
from app.paths import resolve_path

def save_trace(trace_dir: str, trace_id: str, request, response):
    path = resolve_path(trace_dir)
    path.mkdir(parents=True, exist_ok=True)
    record = {'trace_id': trace_id, 'created_at': datetime.now(timezone.utc).isoformat(), 'request': request.model_dump(), 'response': response.model_dump()}
    (path / f'{trace_id}.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
