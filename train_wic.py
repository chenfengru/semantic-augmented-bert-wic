import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from transformers import BertTokenizer

# Import you mode
from config import Config
from models.bert_baseline import BertClassifier
from models.bert_lattice import BertLatticeClassifier
from utils.lattice import LatticeEncoder
from utils.metrics import compute_metrics


def prepare_wic_data(config):
    print("Loading WiC dataset from SuperGLUE...")
    dataset = load_dataset("super_glue", "wic")

    # Constructing the text:
    # We place the target word at the beginning of the sentence and concatenate the two sentences.
    def format_text(examples):
        texts = []
        for word, s1, s2 in zip(examples['word'], examples['sentence1'], examples['sentence2']):
            texts.append(f"Word: {word} | Sent1: {s1} [SEP] Sent2: {s2}")
        return texts

    train_texts = format_text(dataset['train'])
    train_labels = dataset['train']['label']

    # WiC typically uses validation as the test set
    # because the test set does not expose labels.
    val_texts = format_text(dataset['validation'])
    val_labels = dataset['validation']['label']

    return train_texts, train_labels, val_texts, val_labels


class WiCDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, config, lattice_feats=None):
        self.tokenizer = BertTokenizer.from_pretrained(config.bert_model_path)
        self.encodings = self.tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=config.max_seq_len,
            return_tensors="pt"
        )
        self.labels = labels
        self.lattice_feats = lattice_feats

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['label'] = torch.tensor(self.labels[idx])
        if self.lattice_feats is not None:
            item['lattice_feat'] = torch.tensor(self.lattice_feats[idx])
        return item

    def __len__(self):
        return len(self.labels)


def train_one_epoch(model, loader, optimizer, criterion, device, use_lattice):
    model.train()
    total_loss = 0
    for batch in tqdm(loader, desc="Training"):
        input_ids = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        if use_lattice:
            lattice = batch['lattice_feat'].to(device).float()
            logits = model(input_ids, mask, lattice)
        else:
            logits = model(input_ids, mask)

        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device, use_lattice):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            if use_lattice:
                lattice = batch['lattice_feat'].to(device).float()
                logits = model(input_ids, mask, lattice)
            else:
                logits = model(input_ids, mask)

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    return compute_metrics(all_preds, all_labels)


def main():
    config = Config()

    config.bert_model_path = "bert-base-uncased"
    config.max_seq_len = 128
    config.num_classes = 2
    config.lr = 1e-5
    config.epochs = 5

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")


    train_texts, train_labels, val_texts, val_labels = prepare_wic_data(config)

    # Baseline vs Lattice
    for mode in ['baseline', 'lattice']:
        print(f"\n--- Starting Experiment: {mode.upper()} ---")
        use_lattice = (mode == 'lattice')
        config.use_lattice = use_lattice

        # Processing Lattice Features
        lattice_encoder = None
        train_lattice_feats = None
        val_lattice_feats = None

        if use_lattice:
            print("Fitting Lattice Encoder on WiC contexts...")
            lattice_encoder = LatticeEncoder(dim=config.lattice_dim)
            lattice_encoder.fit(train_texts)
            train_lattice_feats = lattice_encoder.transform(train_texts)
            val_lattice_feats = lattice_encoder.transform(val_texts)

            model = BertLatticeClassifier(config, config.num_classes).to(device)
        else:
            model = BertClassifier(config, config.num_classes).to(device)

        train_loader = DataLoader(
            WiCDataset(train_texts, train_labels, config, train_lattice_feats),
            batch_size=config.batch_size, shuffle=True
        )
        val_loader = DataLoader(
            WiCDataset(val_texts, val_labels, config, val_lattice_feats),
            batch_size=config.batch_size
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
        criterion = nn.CrossEntropyLoss()

        best_acc = 0
        for epoch in range(config.epochs):
            avg_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, use_lattice)
            metrics = evaluate(model, val_loader, device, use_lattice)
            print(f"Epoch {epoch + 1}/{config.epochs} | Loss: {avg_loss:.4f} | Val Acc: {metrics['accuracy']:.4f}")

            if metrics['accuracy'] > best_acc:
                best_acc = metrics['accuracy']
                torch.save(model.state_dict(), f"checkpoint_wic_{mode}.pt")

        print(f"Best {mode} Validation Accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()