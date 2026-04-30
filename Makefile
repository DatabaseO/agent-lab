.PHONY: backend frontend test cli

backend:
	cd backend && uvicorn app.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

test:
	cd backend && pytest

cli:
	python scripts/run_local_eval.py --task data/tasks/coding_agent_tasks.jsonl
