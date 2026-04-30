import json
from pathlib import Path

def build_sft_from_traces(runs_dir: Path, out_file: Path) -> int:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_file.open('w', encoding='utf-8') as out:
        for path in sorted(runs_dir.glob('*.json')):
            data = json.loads(path.read_text(encoding='utf-8'))
            req = data.get('request', {})
            resp = data.get('response', {})
            example = {
                'messages':[
                    {'role':'system','content':'你是企业级 Agent，回答必须结构化并尽量引用证据。'},
                    {'role':'user','content':req.get('query','')},
                    {'role':'assistant','content':resp.get('answer','')},
                ],
                'metadata':{'trace_id':data.get('trace_id'), 'source':'agent_trace', 'citations':resp.get('citations', [])},
            }
            if example['messages'][1]['content'] and example['messages'][2]['content']:
                out.write(json.dumps(example, ensure_ascii=False) + '\n')
                n += 1
    return n

def build_continue_pretrain_corpus(source_dir: Path, out_file: Path) -> int:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_file.open('w', encoding='utf-8') as out:
        for path in source_dir.rglob('*'):
            if path.is_file() and path.suffix.lower() in {'.md','.txt','.py'}:
                text = path.read_text(encoding='utf-8', errors='ignore').strip()
                if text:
                    out.write(f"<document path='{path}'>\n{text}\n</document>\n\n")
                    n += 1
    return n
