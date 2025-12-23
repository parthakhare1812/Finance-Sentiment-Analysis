from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# 1. Load Model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/llama-3-8b-bnb-4bit",
    max_seq_length = 2048,
    load_in_4bit = True,
)

# 2. Add LoRA Adapters
model = FastLanguageModel.get_peft_model(
    model,
    r = 16, 
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_alpha = 16,
    bias = "none",
)

# 3. Finance-Specific Prompt Template
prompt_style = """System: You are a Quantitative Financial Analyst. 
Classify the market sentiment of the headline based on the provided context.

### Headline:
{}

### Market Context:
{}

### Sentiment Label (Bullish/Bearish/Neutral):
{}

### Logic:
{}"""

def formatting_prompts_func(examples):
    texts = []
    for h, c, l, r in zip(examples["headline"], examples["context"], examples["label"], examples["reasoning"]):
        text = prompt_style.format(h, c, l, r)
        texts.append(text)
    return { "text" : texts, }

dataset = load_dataset("json", data_files="data/processed/finance_pairs.jsonl", split="train")
dataset = dataset.map(formatting_prompts_func, batched = True)

# 4. Training
trainer = SFTTrainer(
    model = model,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = 2048,
    args = TrainingArguments(
        per_device_train_batch_size = 4,
        gradient_accumulation_steps = 4,
        max_steps = 150,
        learning_rate = 1e-4,
        logging_steps = 1,
        output_dir = "models/finance-analyst-v1",
    ),
)

trainer.train()