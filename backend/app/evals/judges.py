def judge_response(task, response) -> dict:
    text = response.answer.lower()
    hits = sum(1 for kw in task.expected_keywords if kw.lower() in text)
    completeness = min(5, 2 + hits)
    citation_quality = 5 if (not task.require_citations or response.citations) else 2
    groundedness = 4 if response.citations else 2
    comments = [f'命中关键词 {hits}/{len(task.expected_keywords)}']
    comments.append('包含 RAG 引用证据' if response.citations else '未检索到引用证据，需检查索引或问题类型')
    return {'score': completeness + citation_quality + groundedness, 'groundedness': groundedness, 'citation_quality': citation_quality, 'completeness': completeness, 'comments': comments}
