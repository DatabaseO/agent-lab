# 续训 / Continued Pretraining 方案

续训用于让模型吸收领域语料的语言分布和专业术语，通常使用 causal language modeling 目标。

适合语料：合法授权的技术文档、产品手册、代码注释、设计文档、已脱敏知识库。

风险：数据泄露、灾难性遗忘、版权许可、训练成本高、续训后仍需要 SFT 对齐输出行为。

脚本：

- `scripts/continue_pretrain.py`
- `backend/app/training/continue_pretrain.py`
- `configs/continue_pretrain.yaml`
