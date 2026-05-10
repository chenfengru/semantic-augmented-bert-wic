import torch
import torch.nn as nn
from transformers import AutoModel

class BertLatticeClassifier(nn.Module):
    def __init__(self, config, num_labels):
        super().__init__()
        self.bert = AutoModel.from_pretrained(config.model_name)


        self.lattice_proj = nn.Sequential(
            nn.Linear(config.lattice_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.fc = nn.Linear(
            self.bert.config.hidden_size + 128,
            num_labels
        )

    def forward(self, input_ids, attention_mask, lattice_vec):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        cls = outputs.last_hidden_state[:, 0]


        lattice_feat = self.lattice_proj(lattice_vec.float())

        combined = torch.cat([cls, lattice_feat], dim=1)

        return self.fc(combined)


