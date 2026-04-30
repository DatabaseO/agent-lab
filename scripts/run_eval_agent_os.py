import argparse, asyncio, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app.agents.graph import AgentGraph
from app.config import get_settings
from app.schemas_agent import AgentRequest, EvalTask
from app.evals.judges import judge_response

async def main_async(tasks_file: str):
    agent = AgentGraph(get_settings())
    results = []
    for line in Path(tasks_file).read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        task = EvalTask.model_validate_json(line)
        resp = await agent.run(AgentRequest(query=task.query, require_citations=task.require_citations))
        results.append({'task_id':task.task_id, **judge_response(task, resp), 'trace_id':resp.trace_id})
    print(json.dumps(results, ensure_ascii=False, indent=2))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', default='data/evals/agent_eval_tasks.jsonl')
    args = parser.parse_args()
    asyncio.run(main_async(args.tasks))
if __name__ == '__main__': main()
