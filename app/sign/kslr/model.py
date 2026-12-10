"""단어 분류 모델. 학습(train/)과 실시간(realtime/)이 같이 쓴다."""
from pathlib import Path

import torch
from torch import nn

from config import FEAT_DIM

MODEL_PATH = Path(__file__).parent / "train" / "model.pt"


class SignGRU(nn.Module):
    def __init__(self, n_classes: int, hidden: int = 128):
        super().__init__()
        self.gru = nn.GRU(FEAT_DIM, hidden, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=0.3)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden * 2, n_classes))

    def forward(self, x):  # x: (B, SEQ_LEN, FEAT_DIM)
        out, _ = self.gru(x)
        return self.head(out.mean(dim=1))


def load_model(path=MODEL_PATH):
    """-> (model, labels). labels[i] = i번 출력의 단어"""
    ckpt = torch.load(path, map_location="cpu")
    model = SignGRU(len(ckpt["labels"]))
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, ckpt["labels"]
