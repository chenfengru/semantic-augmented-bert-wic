import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer


class TextDataset(Dataset):
    def __init__(self, texts, labels, lattice_feats, config):
        self.texts = texts
        self.labels = labels

        self.lattice_feats = lattice_feats
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.max_len = config.max_len
        self.use_lattice = config.use_lattice

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )

        item = {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.long)
        }


        if self.use_lattice:

            item['lattice_feat'] = torch.tensor(self.lattice_feats[idx], dtype=torch.float)

        return item