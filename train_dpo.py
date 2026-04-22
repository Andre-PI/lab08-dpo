"""
Lab 08 - Alinhamento Humano com DPO
Modelo: TinyLlama-1.1B-Chat (mais leve disponível para DPO)
"""

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig

# ---------------------------------------------------------------------------
# Configurações
# ---------------------------------------------------------------------------
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DATASET_PATH = "hhh_dataset.jsonl"
OUTPUT_DIR = "./dpo-tinyllama-hhh"

# ---------------------------------------------------------------------------
# Quantização 4-bit para economizar memória
# ---------------------------------------------------------------------------
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
print("Carregando tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

# ---------------------------------------------------------------------------
# Modelo Ator (pesos serão atualizados via LoRA)
# ---------------------------------------------------------------------------
print("Carregando modelo ator...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ---------------------------------------------------------------------------
# Modelo de Referência (congelado — usado para calcular a divergência KL)
# ---------------------------------------------------------------------------
print("Carregando modelo de referência (congelado)...")
ref_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

# ---------------------------------------------------------------------------
# Dataset de Preferências
# ---------------------------------------------------------------------------
print("Carregando dataset HHH...")
dataset = load_dataset("json", data_files=DATASET_PATH, split="train")
print(f"Total de exemplos: {len(dataset)}")
print(f"Colunas: {dataset.column_names}")

# ---------------------------------------------------------------------------
# Configuração DPO
# beta = 0.1 → "imposto" sobre desvio do modelo de referência (ver README)
# paged_adamw_32bit → otimizador com paginação para economizar VRAM
# ---------------------------------------------------------------------------
dpo_config = DPOConfig(
    beta=0.1,
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=5e-5,
    optim="paged_adamw_32bit",
    fp16=True,
    logging_steps=10,
    save_steps=50,
    save_total_limit=2,
    max_length=512,
    max_prompt_length=256,
    remove_unused_columns=False,
)

# ---------------------------------------------------------------------------
# DPO Trainer
# ---------------------------------------------------------------------------
trainer = DPOTrainer(
    model=model,
    ref_model=ref_model,
    args=dpo_config,
    train_dataset=dataset,
    processing_class=tokenizer,
)

# ---------------------------------------------------------------------------
# Treino
# ---------------------------------------------------------------------------
print("\nIniciando treinamento DPO...")
trainer.train()

# ---------------------------------------------------------------------------
# Salvar modelo alinhado
# ---------------------------------------------------------------------------
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\nModelo salvo em: {OUTPUT_DIR}")
