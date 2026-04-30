from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass
class ContinuePretrainConfig:
    base_model: str
    corpus_file: str
    output_dir: str
    block_size: int = 2048
    learning_rate: float = 5e-5
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    use_lora: bool = True

def load_config(path: str | Path) -> ContinuePretrainConfig:
    return ContinuePretrainConfig(**yaml.safe_load(Path(path).read_text(encoding='utf-8')))

def train(config_path: str, dry_run: bool = True):
    cfg = load_config(config_path)
    if dry_run:
        print('[DRY RUN] Continued pretraining config:')
        print(cfg)
        return
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, DataCollatorForLanguageModeling
    from peft import LoraConfig, get_peft_model
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, device_map='auto', trust_remote_code=True)
    if cfg.use_lora:
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=16, lora_alpha=32, target_modules='all-linear'))
    raw = load_dataset('text', data_files=cfg.corpus_file, split='train')
    tokenized = raw.map(lambda b: tokenizer(b['text']), batched=True, remove_columns=['text'])
    def group_texts(examples):
        concatenated = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = (len(concatenated['input_ids']) // cfg.block_size) * cfg.block_size
        return {k: [t[i:i+cfg.block_size] for i in range(0, total_length, cfg.block_size)] for k,t in concatenated.items()}
    lm_dataset = tokenized.map(group_texts, batched=True)
    args = TrainingArguments(output_dir=cfg.output_dir, learning_rate=cfg.learning_rate, num_train_epochs=cfg.num_train_epochs, per_device_train_batch_size=cfg.per_device_train_batch_size, gradient_accumulation_steps=cfg.gradient_accumulation_steps, logging_steps=10, save_steps=100)
    trainer = Trainer(model=model, args=args, train_dataset=lm_dataset, data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False))
    trainer.train(); trainer.save_model(cfg.output_dir)
