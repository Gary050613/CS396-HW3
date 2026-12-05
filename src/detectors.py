"""Uniform wrappers around six open-source AI-text detectors.

Every detector exposes `score(texts) -> np.ndarray` of P(AI-generated) in [0, 1],
so all models can be compared with identical metrics.
"""
import time
import numpy as np
import torch
import torch.nn as nn
from transformers import (AutoConfig, AutoModel, AutoModelForSequenceClassification,
                          AutoTokenizer, PreTrainedModel)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DesklibAIDetectionModel(PreTrainedModel):
    """Architecture copied from the desklib/ai-text-detector-v1.01 model card
    (DeBERTa-v3-large + attention-masked mean pooling + 1-logit head)."""
    config_class = AutoConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    def forward(self, input_ids, attention_mask=None, **kw):
        h = self.model(input_ids, attention_mask=attention_mask)[0]
        m = attention_mask.unsqueeze(-1).expand(h.size()).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return {"logits": self.classifier(pooled)}


# name -> (hub id, max tokens, how to turn logits into P(AI))
#   ("softmax", k): P(AI) = softmax(logits)[k]   ("sigmoid", None): P(AI) = sigmoid(logit)
# Label conventions come from each model's config.json / model card.
DETECTORS = {
    "OpenAI-RoBERTa (GPT-2 det.)": ("openai-community/roberta-base-openai-detector", 512, ("softmax", 0)),  # 0=Fake, 1=Real
    "HelloSimpleAI ChatGPT-RoBERTa": ("Hello-SimpleAI/chatgpt-detector-roberta", 512, ("softmax", 1)),  # 1=ChatGPT
    "pritamdeb68 BERTAIDetector": ("pritamdeb68/BERTAIDetector", 512, ("softmax", 1)),                 # 1=AI (card)
    "Abuzaid01 RoBERTa": ("Abuzaid01/Ai_Human_text_detect", 512, ("softmax", 1)),                       # 1=AI (card)
    "desklib DeBERTa-v3-L": ("desklib/ai-text-detector-v1.01", 768, ("sigmoid", None)),                 # card: max_len=768
    "VoightKampff voi-380M": ("VoightKampffLabs/voi-slop-detect-380M", 512, ("sigmoid", None)),
}

# Decision thresholds on P(AI). 0.5 unless the model ships its own yes/no cut.
THRESHOLDS = {name: 0.5 for name in DETECTORS}
THRESHOLDS["VoightKampff voi-380M"] = 0.4256  # `flag_min` from the repo's bands.json (1% val FPR)


class Detector:
    def __init__(self, name, device=None):
        self.name = name
        self.repo, self.max_len, self.head = DETECTORS[name]
        self.device = device or get_device()
        self.tok = AutoTokenizer.from_pretrained(self.repo)
        if "desklib" in self.repo:
            self.model = DesklibAIDetectionModel.from_pretrained(self.repo)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(self.repo)
        self.model = self.model.float().to(self.device).eval()

    @torch.no_grad()
    def score(self, texts, batch_size=8):
        # Sort by length so batches pad less, then restore the original order.
        order = np.argsort([len(t) for t in texts])
        out = np.empty(len(texts), dtype=np.float64)
        for i in range(0, len(texts), batch_size):
            idx = order[i:i + batch_size]
            enc = self.tok([texts[j] for j in idx], truncation=True, max_length=self.max_len,
                           padding=True, return_tensors="pt").to(self.device)
            enc.pop("token_type_ids", None) if "desklib" in self.repo else None
            o = self.model(**enc)
            logits = (o["logits"] if isinstance(o, dict) else o.logits).float()
            kind, k = self.head
            p = torch.sigmoid(logits.reshape(-1)) if kind == "sigmoid" else torch.softmax(logits, -1)[:, k]
            out[idx] = p.cpu().numpy()
        return out

    def free(self):
        del self.model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()
