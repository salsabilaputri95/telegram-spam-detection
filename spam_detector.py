from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)


class SpamDetector:
    def __init__(self, model_path: Optional[Path]) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self.spam_class_ids = self._parse_class_ids(os.getenv("SPAM_CLASS_IDS", ""))
        self.ham_class_ids = self._parse_class_ids(os.getenv("HAM_CLASS_IDS", ""))
        self.threshold = float(os.getenv("SPAM_THRESHOLD", "0.5"))
        if not self.model_path or not self.model_path.exists():
            raise FileNotFoundError(
                f"Model tidak ditemukan di {self.model_path}. Letakkan folder model hasil training Anda di sana."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
        self.model.eval()

        num_labels = int(getattr(self.model.config, "num_labels", 0) or 0)
        if not self.spam_class_ids or not self.ham_class_ids:
            self._apply_default_class_split(num_labels)
        else:
            invalid = [cid for cid in (self.spam_class_ids + self.ham_class_ids) if cid < 0 or cid >= num_labels]
            if invalid:
                logger.warning(
                    "SPAM_CLASS_IDS/HAM_CLASS_IDS contain invalid ids %s for model with %d labels; applying default split.",
                    invalid,
                    num_labels,
                )
                self._apply_default_class_split(num_labels)

    def predict(self, text: str) -> dict[str, Any]:
        try:
            probabilities = self._predict_probabilities_local(text)
        except Exception as e:
            logger.exception("Gagal memprediksi teks: %s", e)
            return {"spam_percent": 50.0, "ham_percent": 50.0, "label": "error"}

        spam_percent = float(probabilities["spam"] * 100.0)
        ham_percent = float(probabilities["ham"] * 100.0)
        label = "spam" if spam_percent >= self.threshold * 100.0 else "bukan spam"
        return {
            "spam_percent": spam_percent,
            "ham_percent": ham_percent,
            "label": label,
        }

    def _predict_probabilities_local(self, text: str) -> dict[str, float]:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        )

        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
            probabilities = torch.softmax(logits, dim=-1).detach().cpu().tolist()

        ham_score = float(sum(probabilities[class_id] for class_id in self.ham_class_ids if class_id < len(probabilities)))
        spam_score = float(sum(probabilities[class_id] for class_id in self.spam_class_ids if class_id < len(probabilities)))
        total = ham_score + spam_score
        if total > 0:
            ham_score /= total
            spam_score /= total

        return {"ham": ham_score, "spam": spam_score}

    @staticmethod
    def _parse_class_ids(raw_value: str) -> list[int]:
        value = raw_value.strip()
        if not value:
            return []
        return [int(part.strip()) for part in value.split(",") if part.strip()]

    def _apply_default_class_split(self, num_labels: int) -> None:
        if num_labels <= 0:
            raise ValueError("Model tidak memiliki num_labels yang valid.")

        if num_labels == 2:
            self.ham_class_ids = [0]
            self.spam_class_ids = [1]
            return

        self.ham_class_ids = [0]
        self.spam_class_ids = list(range(1, num_labels))
