import torch
from torch.utils.data import Dataset, DataLoader
import json
import torch.nn.functional as F
from typing import Dict, List, Optional
from .tokenizer import AminoAcidTokenizer


class AminoAcidDataset(Dataset):
    def __init__(self, seqs: List[str], vocab_path: str):
        self.tokenizer = AminoAcidTokenizer(vocab_path)

        self.encoded_data = [
            torch.tensor(
                self.tokenizer.encode(seq, add_special_tokens=True), dtype=torch.long)
            for seq in seqs
        ]

    def __len__(self):
        return len(self.encoded_data)

    def __getitem__(self, idx):
        return self.encoded_data[idx]


def custom_collate_fn(batch: List[torch.Tensor], pad_id: int) -> Dict[str, torch.Tensor]:
    max_len = max(len(seq) for seq in batch)

    padded_input_ids = []
    attention_masks = []

    for seq in batch:
        current_len = len(seq)
        padding_length = max_len - current_len

        padded_seq = F.pad(seq, (0, padding_length), value=pad_id)
        padded_input_ids.append(padded_seq)

        mask = torch.ones(current_len, dtype=torch.bool)
        mask = F.pad(mask, (0, padding_length), value=False)
        attention_masks.append(mask)

    return {
        'input_ids': torch.stack(padded_input_ids),
        'attention_mask': torch.stack(attention_masks)
    }
