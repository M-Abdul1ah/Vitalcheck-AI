"""
src/text_model.py
-----------------
DermaVC-Text in the app: multilingual text symptom classifier for VitalCheck AI.
Supports English, Roman Urdu, and Urdu script across 28 classes (24 clinical + 4 non-clinical).

Models supported:
- Model A (Default): Fast Character/Word TF-IDF + Logistic Regression (models/text_models/model_a_tfidf.pkl)
- Model C (Transformer): Fine-Tuned Multilingual-MiniLM (models/text_models/model_c_reproducible_best)
- Model C v2: updated fine-tune of the same Transformer (models/text_models/model_c_v2)
- Model R (RNN): word-level and character-level Bidirectional GRU baselines
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.getenv("TEXT_MODELS_DIR", str(ROOT / "models" / "text_models")))
ACTIVE_TYPE_PATH = MODELS_DIR / "active.txt"  # optional production override: tfidf / transformer / rnn
LABEL_MAP_PATH = ROOT / "src" / "label_mapping.json"

MODEL_A_PATH = MODELS_DIR / "model_a_tfidf.pkl"
MODEL_C_PATH = MODELS_DIR / "model_c_reproducible_best"
MODEL_C_V2_PATH = MODELS_DIR / "model_c_v2"
MODEL_R_WORD_PATH = MODELS_DIR / "model_r_bigru.pt"
MODEL_R_CHAR_PATH = MODELS_DIR / "model_r_bigru_char.pt"
MODEL_R_NGRAM_PATH = MODELS_DIR / "model_r_bigru_ngram.pt"

DEFAULT_CONFIDENCE_THRESHOLD = 0.55

NON_CLINICAL_CLASSES = {"greeting", "too_vague", "off_topic", "other_skin"}

# English display name, Urdu display name
LABELS = {
    "eczema": ("Eczema (Atopic Dermatitis)", "ایگزیما (خارش اور سوزش زدہ جلد)"),
    "psoriasis": ("Psoriasis (Scaly Plaques)", "سورائسس (چنبل، چاندی جیسے چھلکے)"),
    "acne": ("Acne Vulgaris (Pimples/Blackheads)", "کیل مہاسے (چہرے اور جسم کے دانے)"),
    "ringworm": ("Ringworm (Tinea Corporis)", "داد / چنبل نما گول دائرہ"),
    "contact_dermatitis": ("Contact Dermatitis", "کانٹیکٹ الرجی (کسی چیز کے چھونے سے سوزش)"),
    "hives": ("Hives (Urticaria)", "پتی / چھپاکی (جلد پر ابھرے سرخ نشانات)"),
    "scabies": ("Scabies (Mite Infestation)", "سکیبیز / رات کی شدید خارش"),
    "cellulitis": ("Cellulitis (Bacterial Skin Infection)", "سیلولائٹس (شدید بیکٹیریل انفیکشن)"),
    "melanoma_warning_signs": ("Melanoma Warning Signs (Suspicious Mole)", "میلانوما کے انتباہی علامات (مشکوک تل)"),
    "dandruff": ("Dandruff (Seborrheic Dermatitis)", "خشکی / سکری (سر کی جلد کی سوزش)"),
    "fungal_infection": ("Fungal Skin Infection", "فنگل انفیکشن (پھپھوندی کا انفیکشن)"),
    "warts": ("Warts (Verruca)", "مسے (جلد کے سخت ابھار)"),
    "impetigo": ("Impetigo (Crusted Sores)", "امپیٹیگو (زرد چھلکوں والے دانے)"),
    "vitiligo": ("Vitiligo (White Patches)", "برص / پھلبہری (سفید داغ)"),
    "heat_rash": ("Heat Rash (Prickly Heat)", "گرمی دانے (پسینے کے دانے)"),
    "sunburn": ("Sunburn", "دھوپ سے جھلسنا"),
    "insect_bites": ("Insect Bites", "کیڑے کے کاٹنے کے نشانات"),
    "dry_skin": ("Dry Skin (Xerosis)", "خشک جلد"),
    "folliculitis": ("Folliculitis (Hair Follicle Infection)", "بالوں کی جڑوں کی سوزش"),
    "boils": ("Boils (Furuncles)", "پھوڑے پھنسیاں"),
    "keratosis_pilaris": ("Keratosis Pilaris", "کھردری جلد (اسٹرابیری اسکن)"),
    "melasma": ("Melasma (Dark Skin Patches)", "جھائیاں (چہرے پر گہرے دھبے)"),
    "cold_sores": ("Cold Sores (Herpes Simplex)", "ہونٹوں کے چھالے"),
    "scalp_lice": ("Scalp Lice (Head Lice)", "سر کی جوئیں"),
    "greeting": ("Greeting / Small Talk", "سلام اور عمومی گفتگو"),
    "too_vague": ("Too Vague / Needs Details", "غیر واضح سوال"),
    "off_topic": ("Off-Topic Query", "غیر متعلقہ سوال"),
    "other_skin": ("Other Skin / Hair / Nail Condition", "جلد یا ناخن کا دیگر مسئلہ")
}

# Maps clinical class to knowledge base entry prefix in data/dermatology_kb.txt
KB_CLASS_MAP = {
    "eczema": "Eczema (atopic dermatitis)",
    "psoriasis": "Psoriasis",
    "acne": "Acne",
    "ringworm": "Ringworm (tinea)",
    "contact_dermatitis": "Contact dermatitis",
    "hives": "Hives (urticaria)",
    "scabies": "Scabies",
    "cellulitis": "Cellulitis (skin infection)",
    "melanoma_warning_signs": "Melanoma warning signs (ABCDE)",
    "dandruff": "Dandruff (seborrheic dermatitis of the scalp)",
    "fungal_infection": "Fungal skin infection (athlete's foot, groin and body fungus)",
    "warts": "Warts",
    "impetigo": "Impetigo",
    "vitiligo": "Vitiligo",
    "heat_rash": "Heat rash (prickly heat)",
    "sunburn": "Sunburn",
    "insect_bites": "Insect bites",
    "dry_skin": "Dry skin (xerosis)",
    "folliculitis": "Folliculitis",
    "boils": "Boils",
    "keratosis_pilaris": "Keratosis pilaris",
    "melasma": "Melasma",
    "cold_sores": "Cold sores",
    "scalp_lice": "Scalp lice (head lice)",
}


class TextModelError(Exception):
    """Raised when the text model fails to load or infer."""


try:  # torch is optional when the TF-IDF model is the active one
    from torch import nn as _torch_nn

    _BiGRUBase = _torch_nn.Module
except Exception:  # pragma: no cover - only on a torch-free install
    _BiGRUBase = object


class _BiGRUClassifier(_BiGRUBase):  # type: ignore[misc,valid-type]
    """Inference counterpart of the BiGRU trained in scripts/train_rnn*_text.py."""

    def __init__(self, vocab_size, embed_dim, hidden, num_classes, dropout):
        import torch
        from torch import nn as _nn

        super().__init__()
        self.embedding = _nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = _nn.GRU(embed_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = _nn.Dropout(dropout)
        self.head = _nn.Linear(hidden * 4, num_classes)

    def forward(self, x, mask):
        import torch

        out, _ = self.gru(self.embedding(x))
        lengths = mask.sum(1).unsqueeze(-1).clamp(min=1)
        mean = (out * mask.unsqueeze(-1)).sum(1) / lengths
        maxpool = out.masked_fill(mask.unsqueeze(-1) == 0, -1e4).max(1).values
        return self.head(self.dropout(torch.cat([mean, maxpool], dim=-1)))


def is_available() -> bool:
    """Returns True if at least one trained text model checkpoint is present."""
    return any(
        p.exists()
        for p in (MODEL_A_PATH, MODEL_R_WORD_PATH, MODEL_R_CHAR_PATH, MODEL_R_NGRAM_PATH)
    ) or any(
        (p / "model.safetensors").exists() for p in (MODEL_C_PATH, MODEL_C_V2_PATH)
    )


def why_unavailable() -> str:
    """Explains why the text model cannot run."""
    if is_available():
        return ""
    return (
        f"Text model checkpoints not found. Expected {MODEL_A_PATH}, a BiGRU "
        f"checkpoint or a transformer under {MODELS_DIR}."
    )


class TextModel:
    """Inference engine for DermaVC-Text."""

    def __init__(self, model_type: Optional[str] = None):
        requested = (model_type or os.getenv("TEXT_MODEL_TYPE", "auto")).lower()
        self.model_type = requested
        self.model_name = ""
        self.pipeline = None
        self.tokenizer = None
        self.transformer = None
        self.rnn = None
        self.rnn_vocab: dict[str, int] = {}
        self.rnn_word_level = False
        self.rnn_analyzer = "char"
        self.rnn_max_len = 160
        self.inv_mapping: dict[int, str] = {}

        self._load()

    def _load(self):
        requested = self.model_type
        if requested == "auto":
            if ACTIVE_TYPE_PATH.exists():
                requested = ACTIVE_TYPE_PATH.read_text(encoding="utf-8").strip().lower() or "tfidf"
            elif MODEL_A_PATH.exists():
                requested = "tfidf"
            elif (MODEL_C_V2_PATH / "model.safetensors").exists():
                requested = "transformer"
            elif any(p.exists() for p in (MODEL_R_NGRAM_PATH, MODEL_R_CHAR_PATH, MODEL_R_WORD_PATH)):
                requested = "rnn"
            elif (MODEL_C_PATH / "model.safetensors").exists():
                requested = "transformer"

        if requested == "rnn_word":
            self._load_rnn(MODEL_R_WORD_PATH, word_level=True)
            return
        if requested in {"rnn_ngram", "ngram", "rnn_char3"}:
            self._load_rnn(MODEL_R_NGRAM_PATH, word_level=False)
            return
        if requested in {"rnn", "rnn_char", "bigru"}:
            path = next(
                (p for p in (MODEL_R_NGRAM_PATH, MODEL_R_CHAR_PATH, MODEL_R_WORD_PATH) if p.exists()),
                MODEL_R_WORD_PATH,
            )
            self._load_rnn(path, word_level=path == MODEL_R_WORD_PATH)
            return
        if requested in {"transformer", "c_v2", "model_c_v2"}:
            path = MODEL_C_V2_PATH if (MODEL_C_V2_PATH / "model.safetensors").exists() else MODEL_C_PATH
            self._load_transformer(path)
            return

        if MODEL_A_PATH.exists():
            import joblib
            try:
                self.pipeline = joblib.load(MODEL_A_PATH)
                self.model_name = "DermaVC-Text Model A (TF-IDF + Logistic Regression)"
                self.model_type = "tfidf"
                return
            except Exception:
                pass  # fall through to a neural checkpoint

        if any(p.exists() for p in (MODEL_R_NGRAM_PATH, MODEL_R_CHAR_PATH, MODEL_R_WORD_PATH)):
            path = next(
                p for p in (MODEL_R_NGRAM_PATH, MODEL_R_CHAR_PATH, MODEL_R_WORD_PATH) if p.exists()
            )
            self._load_rnn(path, word_level=path == MODEL_R_WORD_PATH)
            return
        if (MODEL_C_V2_PATH / "model.safetensors").exists() or (MODEL_C_PATH / "model.safetensors").exists():
            path = MODEL_C_V2_PATH if (MODEL_C_V2_PATH / "model.safetensors").exists() else MODEL_C_PATH
            self._load_transformer(path)
            return
        raise TextModelError(why_unavailable())

    def _load_transformer(self, path: Path):
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(str(path))
            try:
                # Eager attention is needed for attention-rollout explanations.
                self.transformer = AutoModelForSequenceClassification.from_pretrained(
                    str(path), attn_implementation="eager"
                )
            except TypeError:
                self.transformer = AutoModelForSequenceClassification.from_pretrained(str(path))
            self.transformer.eval()

            mapping_file = path / "label_mapping.json"
            if not mapping_file.exists():
                mapping_file = LABEL_MAP_PATH
            with open(mapping_file, "r", encoding="utf-8") as f:
                mapping = json.load(f)
            self.inv_mapping = {int(v): k for k, v in mapping.items()}

            version = "C v2" if path == MODEL_C_V2_PATH else "C"
            self.model_name = f"DermaVC-Text Model {version} (Fine-Tuned Multilingual-MiniLM)"
            self.model_type = "transformer"
        except Exception as e:
            raise TextModelError(f"Failed to load transformer: {e}")

    def _load_rnn(self, path: Path, word_level: bool = False):
        try:
            import torch

            ck = torch.load(str(path), map_location="cpu", weights_only=False)
            cfg = ck.get("config", {}) or {}
            vocab = ck.get("vocab") or ck.get("char2id") or {}
            self.rnn_vocab = vocab
            self.rnn_word_level = word_level
            self.rnn_analyzer = str(cfg.get("analyzer", "word" if word_level else "char"))
            self.rnn_max_len = int(cfg.get("max_len", 96 if word_level else 160))
            self.rnn = _BiGRUClassifier(
                len(vocab),
                int(cfg.get("embed_dim", 128 if word_level else 64)),
                int(cfg.get("hidden", 128)),
                len(ck["label2id"]),
                float(cfg.get("dropout", 0.3)),
            )
            self.rnn.load_state_dict(ck["state_dict"])
            self.rnn.eval()
            self.inv_mapping = {int(v): k for k, v in ck["label2id"].items()}
            self.model_name = (
                "DermaVC-Text Model R (Word BiGRU)" if word_level
                else "DermaVC-Text Model R (Character 3-gram BiGRU)"
                if self.rnn_analyzer == "char3"
                else "DermaVC-Text Model R (Character BiGRU)"
            )
            self.model_type = "rnn"
        except Exception as e:
            raise TextModelError(f"Failed to load BiGRU: {e}")

    def explain(self, text: str, top_label: str, limit: int = 6) -> dict[str, Any]:
        """Return ranked input terms behind a prediction; never raises."""
        from .explainability import explain

        score_fn = None
        if self.model_type == "rnn":
            def score_fn(query: str) -> float:
                for item in self.predict(query, top_k=len(self.inv_mapping))["top"]:
                    if item["label"] == top_label:
                        return item["probability"]
                return 0.0
        return explain(
            text,
            model_type=self.model_type,
            model=self.transformer,
            tokenizer=self.tokenizer,
            pipeline=self.pipeline,
            score_fn=score_fn,
            top_label=top_label,
            limit=limit,
        )

    def predict(self, text: str, top_k: int = 3, temperature: float = 1.0) -> Dict[str, Any]:
        """
        Predicts the top-k skin conditions for the input text query.
        Returns probabilities, human-readable labels, and clinical routing status.
        """
        text = (text or "").strip()
        if not text:
            raise TextModelError("Input text cannot be empty.")

        if self.model_type == "tfidf":
            probs = self.pipeline.predict_proba([text])[0]
            classes = list(self.pipeline.classes_)
            class_prob_pairs = list(zip(classes, probs))
        else:
            import numpy as np
            import torch

            if self.model_type == "rnn":
                import re

                if self.rnn_analyzer == "char3":
                    s = re.sub(r"\s+", " ", text.lower()).strip()
                    padded = "  " + s + "  "
                    pieces = [padded[i : i + 3] for i in range(len(padded) - 2)][: self.rnn_max_len]
                else:
                    pieces = (
                        re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)
                        if self.rnn_word_level else list(text.lower())
                    )
                ids = [self.rnn_vocab.get(p, 1) for p in pieces[: self.rnn_max_len]] or [1]
                x = torch.tensor([ids])
                mask = torch.ones_like(x)
                with torch.no_grad():
                    logits = self.rnn(x, mask).squeeze(0).cpu().numpy()
            else:
                inp = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
                with torch.no_grad():
                    out = self.transformer(**inp)
                    logits = out.logits.squeeze(0).cpu().numpy()

            scaled = logits / max(temperature, 0.01)
            exp_logits = np.exp(scaled - np.max(scaled))
            probs = exp_logits / np.sum(exp_logits)

            classes = [self.inv_mapping.get(i, f"class_{i}") for i in range(len(probs))]
            class_prob_pairs = list(zip(classes, probs))

        # Sort descending by probability
        class_prob_pairs.sort(key=lambda x: x[1], reverse=True)

        top_predictions = []
        for label, prob in class_prob_pairs[:top_k]:
            en_name, ur_name = LABELS.get(label, (label.replace("_", " ").title(), label))
            top_predictions.append({
                "label": label,
                "name": en_name,
                "name_ur": ur_name,
                "probability": round(float(prob), 4),
                "percentage": f"{round(float(prob) * 100, 1)}%",
                "kb_title": KB_CLASS_MAP.get(label)
            })

        top_match = top_predictions[0]
        top_prob = top_match["probability"]
        is_clinical = top_match["label"] not in NON_CLINICAL_CLASSES

        return {
            "top": top_predictions,
            "top_label": top_match["label"],
            "top_name": top_match["name"],
            "top_name_ur": top_match["name_ur"],
            "probability": top_prob,
            "confident": bool(top_prob >= DEFAULT_CONFIDENCE_THRESHOLD),
            "threshold": DEFAULT_CONFIDENCE_THRESHOLD,
            "model": self.model_name,
            "is_clinical": is_clinical,
            "kb_title": top_match["kb_title"]
        }
