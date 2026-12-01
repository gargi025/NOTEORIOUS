"""TrOCR handwriting recogniser with a token-level confidence proxy."""

from __future__ import annotations

from typing import Optional

from PIL import Image


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class HandwritingRecognizer:

    def __init__(self, model_name: Optional[str] = None):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        from app.config import settings

        self._torch = torch
        self.model_name = model_name or settings.trocr_model
        self.device = pick_device()

        self.processor = TrOCRProcessor.from_pretrained(self.model_name)
        # Loaded straight onto the device in float32 (from main: avoids
        # half-precision / device-move issues on MPS).
        self.model = VisionEncoderDecoderModel.from_pretrained(
            self.model_name,
            device_map=self.device,
            dtype=torch.float32,
        )
        self.model.eval()

    def recognize(self, image: Image.Image) -> dict:
        torch = self._torch

        pixel_values = self.processor(
            images=image.convert("RGB"), return_tensors="pt"
        ).pixel_values.to(self.device)

        with torch.no_grad():
            output = self.model.generate(
                pixel_values,
                max_new_tokens=64,
                return_dict_in_generate=True,
                output_scores=True,
            )

        sequences = output.sequences
        text = self.processor.batch_decode(
            sequences, skip_special_tokens=True
        )[0].strip()

        # Probability the model assigned to each token it emitted.
        # sequences[0, 0] is the decoder start token, so step i -> i + 1.
        token_confidences, token_ids = [], []
        for step, logits in enumerate(output.scores):
            if step + 1 >= sequences.shape[1]:
                break
            token_id = sequences[0, step + 1]
            prob = torch.softmax(logits, dim=-1)[0, token_id].item()
            token_confidences.append(prob)
            token_ids.append(int(token_id))

        confidence = (
            sum(token_confidences) / len(token_confidences)
            if token_confidences else 0.0
        )

        return {
            "text": text,
            "confidence": confidence,
            "token_confidences": token_confidences,
            "words": word_confidences(
                self.processor.tokenizer, token_ids, token_confidences
            ),
        }


def word_confidences(tokenizer, token_ids, token_confidences) -> list[dict]:
    """
    Group BPE tokens into words (RoBERTa-style tokens start a new word with
    'Ġ') and give each word the lowest probability among its tokens. Used to
    decide which words the LLM is allowed to correct.
    """
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    words: list[dict] = []
    current_tokens: list[str] = []
    current_conf = 1.0

    def flush():
        nonlocal current_tokens, current_conf
        if current_tokens:
            text = tokenizer.convert_tokens_to_string(current_tokens).strip()
            if text:
                words.append({"text": text, "confidence": current_conf})
        current_tokens, current_conf = [], 1.0

    for token_id, conf in zip(token_ids, token_confidences):
        if token_id in special:
            continue
        token = tokenizer.convert_ids_to_tokens(token_id)
        if token.startswith("Ġ") or token.startswith("▁"):
            flush()
        current_tokens.append(token)
        current_conf = min(current_conf, conf)
    flush()
    return words


recognizer: Optional[HandwritingRecognizer] = None


def get_recognizer() -> HandwritingRecognizer:
    global recognizer
    if recognizer is None:
        recognizer = HandwritingRecognizer()
    return recognizer


def recognize_handwriting(image: Image.Image) -> dict:
    return get_recognizer().recognize(image)
