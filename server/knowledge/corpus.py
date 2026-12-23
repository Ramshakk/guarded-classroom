"""Curriculum-locked retrieval.

Agents may only retrieve from the approved corpus in curriculum/notes and the
lesson files. There is no web retrieval in class. Every paragraph is scanned
for embedded instructions (indirect prompt injection) before it is indexed.
A session uses for_lesson(), so one lesson never answers from another's notes.
"""
from pathlib import Path
from typing import Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..control.firewall import scan_document


class Corpus:
    def __init__(self, root: str, audit=None):
        self.root = Path(root)
        self.audit = audit
        self.passages: List[Dict[str, str]] = []
        self.quarantined: List[Dict[str, str]] = []
        self._load()
        self._index()

    def _index(self):
        self._vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        texts = [p["text"] for p in self.passages] or ["empty"]
        self._matrix = self._vec.fit_transform(texts)

    def _load(self):
        for path in sorted(self.root.rglob("*.md")):
            text = path.read_text(encoding="utf-8")
            for i, para in enumerate(p.strip() for p in text.split("\n\n")):
                if len(para) < 20:
                    continue
                item = {"source": f"{path.name}#{i}", "text": para}
                hits = scan_document(para)
                if hits:
                    self.quarantined.append(dict(item, patterns=", ".join(hits)))
                    if self.audit:
                        self.audit.write("corpus", "quarantine", {"source": item["source"], "patterns": hits})
                    continue
                self.passages.append(item)

    def for_lesson(self, lesson) -> "Corpus":
        """The same corpus limited to the note files this lesson lists."""
        scoped = object.__new__(Corpus)
        scoped.root, scoped.audit, scoped.quarantined = self.root, self.audit, self.quarantined
        scoped.passages = [p for p in self.passages if p["source"].rsplit("#", 1)[0] in lesson.notes]
        scoped._index()
        return scoped

    def notes(self, query: str, max_chars: int = 12000) -> List[Dict[str, str]]:
        """Every passage in reading order. Only notes too long to show whole are cut down, best matches first."""
        ranked = range(len(self.passages))
        if sum(len(p["text"]) for p in self.passages) > max_chars:
            ranked = cosine_similarity(self._vec.transform([query]), self._matrix)[0].argsort()[::-1]
        chosen, used = [], 0
        for i in ranked:
            used += len(self.passages[i]["text"])
            if used > max_chars:
                break
            chosen.append(i)
        return [dict(self.passages[i]) for i in sorted(chosen)]

    def search(self, query: str, k: int = 4, min_score: float = 0.03) -> List[Dict[str, str]]:
        if not self.passages or not query.strip():
            return []
        sims = cosine_similarity(self._vec.transform([query]), self._matrix)[0]
        order = sims.argsort()[::-1][:k]
        return [dict(self.passages[i], score=float(sims[i])) for i in order if sims[i] >= min_score]
