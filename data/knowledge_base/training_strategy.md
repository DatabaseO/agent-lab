# Training Strategy

MiMo Agent OS 的训练策略分为三层：
1. SFT：把高质量 Agent 轨迹转换为 instruction-following 数据，让模型学习结构化回答、工具调用格式和引用规范。
2. LoRA / QLoRA：使用参数高效微调方法降低显存和存储成本，适合原型阶段和领域适配。
3. Continued Pretraining：把领域文档、技术规范、产品手册等转换为 causal language modeling 语料，让模型吸收领域词汇和背景知识。

偏好学习数据不应伪造。可以通过人工评审、A/B 输出对比或评测模型生成 chosen/rejected pairs。
