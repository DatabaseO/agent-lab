from app.evaluator import evaluate_response
from app.schemas import Task


def test_evaluator_scores_agent_style_answer():
    task = Task(
        task_id="t1",
        title="Bug 修复",
        scenario="bugfix",
        prompt="请修复 bug",
        expected_output="原因、修复方案、测试",
    )
    content = """
### 原因
输入为空时没有处理。

### 修复
增加空值判断。

### 测试
添加 pytest 用例覆盖边界情况。

### 风险
注意兼容旧版本。
"""
    result = evaluate_response(task, content)
    assert result.total_score >= 12
    assert result.correctness >= 3
