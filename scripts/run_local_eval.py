import argparse
import asyncio
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.llm_client import LLMClient
from app.schemas import Task
from app.evaluator import evaluate_response


async def run(task_file: Path):
    settings = get_settings()
    client = LLMClient(settings)

    print("MiMo Agent Lab - Local Evaluation")
    print(f"Provider: {settings.llm_provider}")
    print("-" * 60)

    with task_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            task = Task.model_validate_json(line)
            response = await client.complete(task.prompt)
            result = evaluate_response(task, response.content)
            print(f"[{task.task_id}] {task.title}")
            print(f"Model: {response.model}")
            print(f"Tokens: input={response.input_tokens}, output={response.output_tokens}")
            print(f"Latency: {response.latency_ms}ms")
            print(f"Score: {result.total_score}/20")
            print("Comments:", "；".join(result.comments))
            print("-" * 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="data/tasks/coding_agent_tasks.jsonl")
    args = parser.parse_args()
    asyncio.run(run(Path(args.task)))


if __name__ == "__main__":
    main()
