import os
from tokenizers.implementations import  BertWordPieceTokenizer
from transformers import BertConfig
from transformers import BertTokenizer
from transformers import BertForMaskedLM
from transformers import DataCollatorForLanguageModeling
from transformers import Trainer, TrainingArguments

PATH = os.getcwd()
SAVE_MODEL = os.getcwd()

tokenizer = BertWordPieceTokenizer()
tokenizer.train(files= "kant.txt", vocab_size=52_000, min_frequency=2, special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"])
vocab_path, = tokenizer.save_model(SAVE_MODEL )
tokenizer = BertTokenizer(vocab=vocab_path, model_max_length=512)

print(tokenizer("For it is in reality vain to profess"))

config = BertConfig(
    vocab_size=52_000,
    pad_token_id=tokenizer.pad_token_id,
    max_position_embeddings=514,
    num_attention_heads=12,
    num_hidden_layers=6,
    type_vocab_size=1,
)

model = BertForMaskedLM(config=config)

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


