import argparse, asyncio, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app.agents.graph import AgentGraph
from app.config import get_settings
from app.schemas_agent import AgentRequest

async def main_async(query: str):
    resp = await AgentGraph(get_settings()).run(AgentRequest(query=query))
    print(resp.answer)
    print('\ntrace_id:', resp.trace_id)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--query', required=True)
    args = parser.parse_args()
    asyncio.run(main_async(args.query))
if __name__ == '__main__': main()
