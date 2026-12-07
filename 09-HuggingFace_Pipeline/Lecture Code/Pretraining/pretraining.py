import os
from tokenizers import ByteLevelBPETokenizer
from tokenizers.models import BPE
from transformers import RobertaConfig
from transformers import RobertaTokenizerFast
from transformers import RobertaForMaskedLM
from transformers import DataCollatorForLanguageModeling
from transformers import Trainer, TrainingArguments
from pathlib import Path

PATH = os.getcwd()
SAVE_MODEL = os.getcwd()

#paths = [str(x) for x in Path(".").glob("**/*.txt")]

# Initialize a tokenizer
tokenizer = ByteLevelBPETokenizer()

#tokenizer.train(files=paths, vocab_size=52_000, min_frequency=2, special_tokens=["<s>","<pad>", "</s>","<unk>", "<mask>",])
tokenizer.train(files= "kant.txt", vocab_size=52_000, min_frequency=2, special_tokens=["<s>","<pad>", "</s>","<unk>", "<mask>",])


tokenizer.save_model(SAVE_MODEL)

vocab, merges = BPE.read_file(SAVE_MODEL + "/vocab.json", SAVE_MODEL + "/merges.txt")
tokenizer = RobertaTokenizerFast(vocab=vocab, merges=merges, model_max_length=512)

print(tokenizer("For it is in reality vain to profess"))

config = RobertaConfig(
    vocab_size=52_000,
    max_position_embeddings=514,
    num_attention_heads=12,
    num_hidden_layers=6,
    type_vocab_size=1,
)

model = RobertaForMaskedLM(config=config)

print(model.num_parameters())

with open("kant.txt", encoding="utf-8") as corpus:
    lines = [line.rstrip("\r\n") for line in corpus if line.strip()]

encoded = tokenizer(
    lines,
    truncation=True,
    max_length=128,
    return_special_tokens_mask=True,
)
dataset = [
    {name: values[index] for name, values in encoded.items()}
    for index in range(len(lines))
]

data_collator = DataCollatorForLanguageModeling( tokenizer=tokenizer, mlm=True, mlm_probability=0.15)
training_args = TrainingArguments(
    output_dir= SAVE_MODEL,
    num_train_epochs=1,
    per_device_train_batch_size=64,
    save_steps=10_000,
    save_total_limit=2,
    prediction_loss_only=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=dataset,
    processing_class=tokenizer,
)

trainer.train()
trainer.save_model(SAVE_MODEL)
