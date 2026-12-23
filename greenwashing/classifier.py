"""ClimateBERT fine-tuned to score a claim as greenwashing or not."""

import numpy as np
import torch
from torch import nn
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments, set_seed)

BASE_MODEL = "climatebert/distilroberta-base-climate-f"
MAX_LENGTH = 64      # the longest training claim is 33 words
EPOCHS = 5


class ClaimDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encoded = tokenizer(list(texts), truncation=True,
                                 padding="max_length", max_length=MAX_LENGTH)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.encoded.items()}
        item["labels"] = torch.tensor(int(self.labels[i]))
        return item


class WeightedTrainer(Trainer):
    """Weights the rarer greenwashing class by its inverse frequency.

    Without this, the model learns that 'not greenwashing' is the safe guess.
    """

    def __init__(self, *args, positive_weight=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.positive_weight = positive_weight

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        weight = torch.tensor([1.0, self.positive_weight],
                              dtype=outputs.logits.dtype,
                              device=outputs.logits.device)
        loss = nn.CrossEntropyLoss(weight=weight)(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


def train(texts, labels, seed, output_dir="runs", base_model=BASE_MODEL,
          epochs=EPOCHS, positive_weight=None):
    """Fine-tune on labelled claims (1 = greenwashing)."""
    labels = np.asarray(labels)
    if positive_weight is None:
        positive_weight = float((labels == 0).sum() / (labels == 1).sum())
    set_seed(seed)   # the classification head starts from random weights
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(base_model,
                                                               num_labels=2)
    args = TrainingArguments(
        output_dir=str(output_dir), num_train_epochs=epochs,
        per_device_train_batch_size=16, learning_rate=2e-5, seed=seed,
        eval_strategy="no", save_strategy="no", logging_strategy="no",
        report_to="none")
    WeightedTrainer(model=model, args=args, positive_weight=positive_weight,
                    train_dataset=ClaimDataset(texts, labels, tokenizer)
                    ).train()
    return tokenizer, model


def load(folder):
    return (AutoTokenizer.from_pretrained(folder),
            AutoModelForSequenceClassification.from_pretrained(folder))


def predict(texts, tokenizer, model, batch_size=32):
    """Probability of greenwashing for each text."""
    model.eval()
    texts, out = list(texts), []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tokenizer(texts[i:i + batch_size], truncation=True,
                              padding=True, max_length=MAX_LENGTH,
                              return_tensors="pt").to(model.device)
            out.append(torch.softmax(model(**batch).logits, dim=1)[:, 1].cpu())
    return torch.cat(out).numpy()
