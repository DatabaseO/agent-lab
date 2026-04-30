import ast
import operator
from typing import Any, Dict

SAFE_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}

def safe_calculator(expr: str) -> str:
    def eval_node(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)): return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPS: return SAFE_OPS[type(node.op)](eval_node(node.left), eval_node(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPS: return SAFE_OPS[type(node.op)](eval_node(node.operand))
        raise ValueError('Unsupported expression')
    return str(eval_node(ast.parse(expr, mode='eval').body))

def repo_analyzer_stub(query: str) -> Dict[str, Any]:
    return {'summary': '代码仓库分析工具占位实现。生产环境可接入 tree-sitter、ripgrep、GitHub API。', 'query': query, 'suggested_files': ['backend/app/agents/graph.py', 'backend/app/rag/pipeline.py', 'backend/app/training/sft_lora.py']}

def sql_tool_stub(query: str) -> Dict[str, Any]:
    return {'sql': 'SELECT scenario, AVG(score) FROM eval_runs GROUP BY scenario;', 'rows': [], 'note': 'Mock SQL tool. Production can connect to PostgreSQL with approval guardrails.'}

TOOLS = {'calculator': safe_calculator, 'repo_analyzer': repo_analyzer_stub, 'sql': sql_tool_stub}
