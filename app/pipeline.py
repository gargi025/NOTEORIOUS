"""
End-to-end processing of one handwritten page.

    image
      -> (optional) preprocessing
      -> PaddleOCR region detection
      -> TrOCR recognition per crop                 [confidence per line]
      -> (LLM) OCR post-correction                  [raw text kept]
      -> logical sentences with source-line provenance
      -> triples (LLM extractor, regex fallback)
      -> knowledge graph
      -> per sentence: semantic, leave-one-out KG, domain/fact check
      -> reliability score + review action

All heavy components are injected so tests can run without models, and so
the Streamlit app can cache them between runs.
"""

from __future__ import annotations

import logging
import os
import tempfile
from typing import Optional, Union

import numpy as np
from PIL import Image

from app.config import settings
from app.correction import OCRCorrector
from app.domain_consistency import check_batch, get_domain_checker
from app.extraction import extract_batch, get_extractor
from app.kg_consistency import check_triples_against_graph
from app.knowledge import KnowledgeGraphBuilder
from app.reliability import calculate_reliability
from app.text_merger import merge_logical_lines_with_sources, sentence_confidence

log = logging.getLogger(__name__)

_AUTO = object()


def crop_region(box, boxes, size, pad_y_ratio=None, pad_x_ratio=None):
    """
    Padded crop for one detected line. Padding scales with the line height
    and never extends past a neighbouring line's box, because TrOCR reads a
    single line and hallucinates when fragments of other lines are visible.
    """
    pad_y_ratio = settings.crop_pad_y_ratio if pad_y_ratio is None else pad_y_ratio
    pad_x_ratio = settings.crop_pad_x_ratio if pad_x_ratio is None else pad_x_ratio

    width, height = size
    x1, y1, x2, y2 = box
    h = max(1, y2 - y1)
    pad_y, pad_x = round(h * pad_y_ratio), round(h * pad_x_ratio)

    top, bottom = y1 - pad_y, y2 + pad_y
    centre = (y1 + y2) / 2
    for ox1, oy1, ox2, oy2 in boxes:
        if (ox1, oy1, ox2, oy2) == tuple(box):
            continue
        if min(x2, ox2) - max(x1, ox1) <= 0:      # no horizontal overlap
            continue
        other_centre = (oy1 + oy2) / 2
        if other_centre < centre:                 # line above
            top = max(top, min(y1, oy2))
        elif other_centre > centre:               # line below
            bottom = min(bottom, max(y2, oy1))

    return (max(0, x1 - pad_x), max(0, int(top)), min(width, x2 + pad_x), min(height, int(bottom)))


class HandwritingPipeline:

    def __init__(
        self,
        detector=None,
        recognizer=None,
        embedder=None,
        llm=_AUTO,
        preprocess: Optional[bool] = None,
        use_llm_correction: Optional[bool] = None,
    ):
        if detector is None:
            from app.line_detector import TextLineDetector
            detector = TextLineDetector()
        if recognizer is None:
            from app.ocr import get_recognizer
            recognizer = get_recognizer()
        if embedder is None:
            from app.semantic_consistency import get_embedder
            embedder = get_embedder()
        if llm is _AUTO:
            from app.llm import get_llm
            llm = get_llm()

        self.detector = detector
        self.recognizer = recognizer
        self.embedder = embedder
        self.llm = llm
        self.preprocess = settings.preprocess if preprocess is None else preprocess
        self.use_llm_correction = (
            settings.llm_ocr_correction
            if use_llm_correction is None else use_llm_correction
        )

        self.extractor = get_extractor(llm)
        self.domain_checker = get_domain_checker(llm)
        self.knowledge_builder = KnowledgeGraphBuilder(self.extractor)

    # ------------------------------------------------------------------
    # Stages
    # ------------------------------------------------------------------

    def _load(self, image: Union[str, Image.Image]) -> Image.Image:
        from app.preprocessing import load_image, prepare_page

        img = load_image(image) if isinstance(image, str) else image.convert("RGB")
        if self.preprocess:
            img = prepare_page(img)
        return img

    def _detect(self, image: Image.Image):
        # PaddleOCR is most reliable with a file path, so write the
        # (possibly preprocessed) page to a temp file.
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            image.save(path)
            return self.detector.detect(path)
        finally:
            os.remove(path)

    def _recognize(self, image: Image.Image, boxes) -> list[dict]:
        lines = []
        for index, box in enumerate(boxes):
            crop = image.crop(crop_region(box, boxes, image.size))
            ocr = self.recognizer.recognize(crop)
            lines.append({
                "index": index,
                "page": 0,
                "box": tuple(box),
                "crop": crop,
                "raw_text": ocr["text"],
                "text": ocr["text"],
                "confidence": float(ocr["confidence"]),
                "words": ocr.get("words") or [],
                "corrected": False,
                "correction_rejected": False,
            })
        return lines

    def _correct(self, lines: list[dict]) -> None:
        if not (self.llm and self.use_llm_correction and lines):
            return
        results = OCRCorrector(self.llm).correct(
            [l["raw_text"] for l in lines],
            word_confidences=[l.get("words") or [] for l in lines],
        )
        for line, fix in zip(lines, results):
            line["text"] = fix["text"]
            line["corrected"] = fix["corrected"]
            line["correction_rejected"] = fix["rejected"]
            line["blocked_changes"] = fix["blocked"]

    def _semantic_scores(self, sentences: list[str]) -> list[float]:
        if len(sentences) < 2:
            return [0.5] * len(sentences)

        vectors = self.embedder.embed(sentences)
        scores = []
        for i in range(len(sentences)):
            context = np.delete(vectors, i, axis=0).mean(axis=0)
            norm = np.linalg.norm(context)
            if norm == 0:
                scores.append(0.5)
                continue
            similarity = float(np.dot(vectors[i], context / norm))
            scores.append((similarity + 1.0) / 2.0)
        return scores

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, image: Union[str, Image.Image]) -> dict:
        return self.process_pages([image])

    def process_pages(self, images, progress=None) -> dict:
        """
        Process several pages as one note. Lines keep a `page` index and
        sentences never continue across a page break unless the text says
        so (the merger sees the lines in reading order either way).
        """

        pages, physical = [], []
        for page_index, image in enumerate(images):
            page = self._load(image)
            pages.append(page)
            lines = self._recognize(page, self._detect(page))
            for line in lines:
                line["page"] = page_index
                line["index"] = len(physical)
                physical.append(line)
            if progress:
                progress(page_index + 1, len(images))

        self._correct(physical)
        result = self.analyse_lines(physical, page=pages[0] if pages else None)
        result["pages"] = pages
        return result

    def analyse_text(self, text: str) -> dict:
        """Run the post-OCR stages on typed text (one physical line per row)."""
        physical = [
            {
                "index": i, "box": None, "crop": None, "page": 0,
                "raw_text": line, "text": line, "confidence": 1.0,
                "corrected": False, "correction_rejected": False,
            }
            for i, line in enumerate(l for l in text.splitlines() if l.strip())
        ]
        return self.analyse_lines(physical)

    def analyse_lines(self, physical: list[dict], page=None) -> dict:
        texts = [l["text"] for l in physical]
        confidences = [l["confidence"] for l in physical]

        logical = merge_logical_lines_with_sources(texts)
        sentences = [s.text for s in logical]

        triples = extract_batch(self.extractor, sentences)
        graph = self.knowledge_builder.build_from_triples(triples)
        semantic = self._semantic_scores(sentences)

        domains = check_batch(self.domain_checker, sentences, triples, " ".join(sentences))

        results = []
        for i, sentence in enumerate(logical):
            others_graph = self.knowledge_builder.build_from_triples(triples, exclude=i)
            kg = check_triples_against_graph(triples[i], others_graph)

            domain = domains[i]

            confidence = sentence_confidence(sentence, texts, confidences)
            reliability = calculate_reliability(
                ocr_confidence=confidence,
                semantic_score=semantic[i],
                kg_consistent=kg["consistent"],
                domain_consistent=domain["consistent"],
                kg_score=kg["score"],
                domain_score=domain["score"],
            )

            raw_text = " ".join(physical[j]["raw_text"] for j in sentence.source_lines)

            results.append({
                "line_number": i + 1,
                "text": sentence.text,
                "raw_text": raw_text,
                "section": sentence.section,
                "kind": sentence.kind,
                "source_lines": sentence.source_lines,
                "corrected": any(physical[j]["corrected"] for j in sentence.source_lines),
                "confidence": confidence,
                "semantic_score": semantic[i],
                "triples": [t.__dict__ for t in triples[i]],
                "kg_score": kg["score"],
                "kg_consistent": kg["consistent"],
                "kg_conflicts": kg["conflicts"],
                "kg_novel": kg["novel"],
                "domain_verdict": domain["verdict"],
                "domain_score": domain["score"],
                "domain_consistent": domain["consistent"],
                "domain_conflicts": domain["conflicts"],
                "domain_explanation": domain.get("explanation", ""),
                "domain_correction": domain.get("correction", ""),
                "domain_checker": domain.get("checker", ""),
                "reliability_score": reliability["score"],
                "action": reliability["action"],
            })

        return {
            "lines": results,
            "graph": graph,
            "physical_lines": physical,
            "logical_sentences": sentences,
            "page": page,
            "llm": getattr(self.llm, "name", None),
            "extractor": getattr(self.extractor, "name", "rules"),
            "domain_checker": getattr(self.domain_checker, "name", "rules"),
        }
