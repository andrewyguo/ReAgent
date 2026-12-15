"""The weighted prompt set: one iteration's prompts, each a whole FLUX prompt with an id and an
integer weight (= how many images to draw from it), saved as `1_prompts/prompts.yaml`.

With factorized prompts an entry is a (scene, capture style) pair: the scene writer authors scenes
and the style mix splits each scene's images across the styles they drew (prompts/styles.py), so
`len(self)` counts pairs and `n_scenes` counts what the model wrote. Python owns only the
arithmetic here; the content is not validated.
"""
from __future__ import annotations

import random
from pathlib import Path

import yaml


class PromptSet:
    def __init__(self, entries: list, reasoning: str = "", iter: int | None = None,
                 quota: int | None = None, planner: dict | None = None):
        self.entries = entries              # [{id, weight, text, ...}]
        self.reasoning = reasoning
        self.iter = iter
        self.quota = quota
        self.planner = planner or {}

    def __len__(self):
        return len(self.entries)

    @property
    def n_scenes(self) -> int:
        """Distinct authored scenes behind the entries (an unstyled entry is its own scene)."""
        return len({e.get("scene_id") or e.get("id") for e in self.entries})

    @classmethod
    def load(cls, path) -> "PromptSet":
        d = yaml.safe_load(Path(path).read_text()) or {}
        return cls(d.get("prompts") or [], d.get("reasoning", ""),
                   d.get("iter"), d.get("quota"), d.get("planner"))

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(
            {"iter": self.iter, "quota": self.quota, "n_prompts": len(self.entries),
             "n_scenes": self.n_scenes,
             "planner": self.planner, "reasoning": self.reasoning, "prompts": self.entries},
            sort_keys=False, width=100, allow_unicode=True, default_flow_style=False))

    def normalize_weights(self, quota: int) -> dict:
        """Rescale the model's weights to sum exactly to `quota` (largest remainder, at least one
        image per prompt), keeping their proportions. The model's own sums are not usable as
        counts. Returns {before, after, n_prompts}."""
        n = len(self.entries)
        if n == 0:
            return {"before": 0, "after": 0, "n_prompts": 0}
        quota = max(n, int(quota))          # every prompt gets >= 1 image
        raw = [max(0.0, float(e.get("weight") or 0)) for e in self.entries]
        before = int(round(sum(raw)))
        if sum(raw) <= 0:
            raw = [1.0] * n                 # degenerate: uniform
        rest = quota - n
        share = [r / sum(raw) * rest for r in raw]
        counts = [int(s) for s in share]
        for i in sorted(range(n), key=lambda i: -(share[i] - counts[i]))[:rest - sum(counts)]:
            counts[i] += 1
        for e, c in zip(self.entries, counts):
            e["weight"] = c + 1
        return {"before": before, "after": sum(e["weight"] for e in self.entries),
                "n_prompts": n}

    def generation_order(self, n: int, seed) -> list:
        """`n` entries in the order images are generated: the multiset (each entry repeated
        `weight` times) shuffled, then further shuffled cycles when more rows are needed."""
        multiset = [e for e in self.entries for _ in range(max(1, int(e.get("weight") or 1)))]
        if not multiset:
            raise RuntimeError("[prompt_set] empty prompt set — nothing to generate from")
        out, cycle = [], 0
        while len(out) < n:
            block = list(multiset)
            random.Random(f"{seed}|cycle{cycle}").shuffle(block)
            out.extend(block)
            cycle += 1
        return out[:n]
