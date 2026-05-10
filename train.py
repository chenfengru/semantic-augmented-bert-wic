import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import json
import os
from tqdm import tqdm
from datasets import load_dataset

# import you model
from config import Config
from utils.dataset import TextDataset
from utils.lattice import LatticeEncoder
from utils.metrics import compute_metrics
from utils.seed import set_seed
from models.bert_baseline import BertClassifier
from models.bert_lattice import BertLatticeClassifier


def train_one_epoch(model, dataloader, optimizer, criterion, config, device):
    model.train()
    total_loss = 0
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        input_ids = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        if config.use_lattice:
            lattice = batch['lattice_feat'].to(device).float()
            outputs = model(input_ids, mask, lattice)
        else:
            outputs = model(input_ids, mask)

        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
    return total_loss / len(dataloader)


def evaluate(model, dataloader, config, device):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            if config.use_lattice:
                lattice = batch['lattice_feat'].to(device).float()
                logits = model(input_ids, mask, lattice)
            else:
                logits = model(input_ids, mask)

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    return compute_metrics(all_preds, all_labels)


def main():
    set_seed(42)
    config = Config()
    # For MacBook M4 Pro
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 1. Download AG News  ---
    print("Loading AG News dataset...")
    raw_datasets = load_dataset("ag_news")

    # Updated to 10,000 for better generalization
    train_texts = raw_datasets['train']['text'][:10000]
    train_labels = raw_datasets['train']['label'][:10000]
    # Increase test set as well for more reliable evaluation
    test_texts = raw_datasets['test']['text'][:2000]
    test_labels = raw_datasets['test']['label'][:2000]

    num_labels = 4  # AG News have 4 categories

    # --- 2. Lattice Encoder ---
    lattice_feats_train = None
    lattice_feats_test = None
    if config.use_lattice:
        print("Fitting Lattice Encoder...")
        encoder = LatticeEncoder(dim=config.lattice_dim)
        encoder.fit(train_texts)
        lattice_feats_train = encoder.transform(train_texts)
        lattice_feats_test = encoder.transform(test_texts)

    # --- 3. Dataset & Dataloader ---
    train_dataset = TextDataset(train_texts, train_labels, lattice_feats_train, config)
    test_dataset = TextDataset(test_texts, test_labels, lattice_feats_test, config)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size)

    # --- 4. Initialization ---
    if config.use_lattice:
        model = BertLatticeClassifier(config, num_labels).to(device)
    else:
        model = BertClassifier(config, num_labels).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    criterion = nn.CrossEntropyLoss()

    # --- 5. Training loop---
    best_f1 = 0
    final_metrics = {}

    for epoch in range(config.epochs):
        print(f"\nEpoch {epoch + 1}/{config.epochs}")
        loss = train_one_epoch(model, train_loader, optimizer, criterion, config, device)
        metrics = evaluate(model, test_loader, config, device)
        print(f"Test Metrics: {metrics}")


        if metrics['macro_f1'] > best_f1:
            best_f1 = metrics['macro_f1']
            final_metrics = metrics
            mode_name = "lattice" if config.use_lattice else "baseline"
            torch.save(model.state_dict(), f"checkpoint_{mode_name}.pt")

    # --- 6. save the result ---
    results = {
        "model_type": "Lattice" if config.use_lattice else "Baseline",
        "dataset": "AG_News (Subset)",
        "results": final_metrics
    }

    file_suffix = "lattice" if config.use_lattice else "baseline"
    with open(f"results_{file_suffix}.json", 'w') as f:
        json.dump(results, f, indent=4)
    print(f"\nDone! Results saved to results_{file_suffix}.json")


if __name__ == "__main__":
    main()