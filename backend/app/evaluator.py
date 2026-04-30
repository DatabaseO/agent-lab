from .schemas import EvaluationResult, Task


KEYWORDS = {
    "bugfix": ["原因", "修复", "测试", "复现", "patch", "bug"],
    "test_generation": ["测试", "边界", "断言", "pytest", "jest", "vitest"],
    "refactor": ["重构", "可读性", "重复", "风险", "兼容"],
    "issue_planning": ["步骤", "文件", "计划", "PR", "验收"],
    "repo_qa": ["模块", "流程", "依赖", "架构", "关系"],
}


def bounded_score(value: int) -> int:
    return max(1, min(5, value))


def evaluate_response(task: Task, content: str) -> EvaluationResult:
    text = content.lower()
    length = len(content)

    correctness = 2
    clarity = 2
    completeness = 2
    agent_readiness = 2
    comments = []

    scenario_keywords = KEYWORDS.get(task.scenario, [])
    keyword_hits = sum(1 for kw in scenario_keywords if kw.lower() in text)

    if length > 600:
        completeness += 1
    if length > 1200:
        completeness += 1

    if any(marker in content for marker in ["1.", "2.", "- ", "###", "```"]):
        clarity += 1

    if keyword_hits >= 2:
        correctness += 1
    if keyword_hits >= 4:
        correctness += 1

    if any(word in text for word in ["测试", "test", "验证", "风险", "回滚"]):
        agent_readiness += 1
    if any(word in text for word in ["步骤", "plan", "任务", "文件", "命令"]):
        agent_readiness += 1

    if "不确定" in content or "需要更多信息" in content:
        comments.append("模型主动说明不确定性，适合真实工程场景。")
    if "测试" in content or "test" in text:
        comments.append("输出包含测试或验证思路。")
    if "风险" in content or "兼容" in content:
        comments.append("输出考虑到工程风险。")
    if not comments:
        comments.append("输出可作为初稿，但需要人工补充验证。")

    correctness = bounded_score(correctness)
    clarity = bounded_score(clarity)
    completeness = bounded_score(completeness)
    agent_readiness = bounded_score(agent_readiness)
    total = correctness + clarity + completeness + agent_readiness

    return EvaluationResult(
        correctness=correctness,
        clarity=clarity,
        completeness=completeness,
        agent_readiness=agent_readiness,
        total_score=total,
        comments=comments,
    )
