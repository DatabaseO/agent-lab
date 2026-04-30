# 微调方案：SFT + LoRA / QLoRA

适合微调：固定输出格式、工具调用协议、企业术语、代码审查规范、RAG 引用格式、常见任务拆解模式。

不适合只靠微调：高频更新事实、大量私有文档、必须精确引用的内容。这些应优先使用 RAG。

脚本：

- `scripts/train_sft_lora.py`
- `backend/app/training/sft_lora.py`
- `configs/sft_lora.yaml`

默认 dry-run，避免无 GPU 环境误启动训练。
