# API 文档

## GET /health

检查后端状态。

```json
{
  "status": "ok",
  "provider": "mock",
  "model": "mock"
}
```

## GET /tasks

返回所有评测任务。

## GET /runs

返回历史运行记录。

## POST /runs

运行一个评测任务。

请求：

```json
{
  "task_id": "bugfix-001",
  "max_tokens": 1800,
  "temperature": 0.2
}
```

响应：

```json
{
  "run_id": "...",
  "task": {},
  "response": {},
  "evaluation": {},
  "created_at": "..."
}
```
