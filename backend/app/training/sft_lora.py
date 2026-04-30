from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass
class SFTConfig:
    base_model: str
    train_file: str
    output_dir: str
    max_seq_length: int = 2048
    learning_rate: float = 2e-4
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    use_qlora: bool = True

def load_config(path: str | Path) -> SFTConfig:
    return SFTConfig(**yaml.safe_load(Path(path).read_text(encoding='utf-8')))

def train(config_path: str, dry_run: bool = True):
    cfg = load_config(config_path)
    if dry_run:
        print('[DRY RUN] SFT + LoRA / QLoRA config:')
        print(cfg)
        return
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig
    from trl import SFTTrainer, SFTConfig as TRLSFTConfig
    import torch
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16) if cfg.use_qlora else None
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, quantization_config=quant_config, device_map='auto', trust_remote_code=True)
    peft_config = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, bias='none', task_type='CAUSAL_LM', target_modules='all-linear')
    dataset = load_dataset('json', data_files=cfg.train_file, split='train')
    args = TRLSFTConfig(output_dir=cfg.output_dir, max_seq_length=cfg.max_seq_length, learning_rate=cfg.learning_rate, num_train_epochs=cfg.num_train_epochs, per_device_train_batch_size=cfg.per_device_train_batch_size, gradient_accumulation_steps=cfg.gradient_accumulation_steps, logging_steps=10, save_steps=100)
    trainer = SFTTrainer(model=model, args=args, train_dataset=dataset, peft_config=peft_config, processing_class=tokenizer)
    trainer.train()
    trainer.save_model(cfg.output_dir)
