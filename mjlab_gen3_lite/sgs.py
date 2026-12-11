"""Success Guided Sampling: which of a fixed pool of start states an episode begins from.

From Zhang et al., "A Balanced Data Diet: Addressing the Exploration Bottleneck in
Mega-Scale RL for Robot Control" (CoRL 2026, arXiv 2610.12465), section 3.2 and
appendix B.2. No code was released with the paper (11 Dec 2026), so this is written
from its equations and checked against the weight table on its project page
(tests/test_sgs.py).

Each state i of the pool keeps its last H episode outcomes; p_i is their mean. A state
is drawn with probability softmax(l / max(T, 1)), where

    w_i = max((p_i + eps)^(kappa t) * (1 - p_i + eps)^(kappa (1 - t)), eps)
    l_i = log(w_i + eps)

a Beta-shaped bump that peaks at success rate t. States the policy always solves and
states it never solves are both drawn less, never not at all.

What the paper does not say, decided here: a state with no outcome yet counts as
p = t, so it is drawn at the highest rate until it has been tried.

Against the public code nearest to this (read 11 Dec 2026):

- Isaac Lab's ``isaaclab.envs.reset`` (``ResetStateSampler``, ``BetaSamplingScoreCfg``)
  has the same bump scaled to 1 at its peak and adds a constant instead of using eps and
  a temperature: weight = uniform_weight + weight * bump. Its untried states count as
  p = 0. Its ``valid`` flag keeps episodes that were cut short out of the histories;
  ``Bank.finish`` has the same.
- Dividing l by T before the softmax is raising the weight to the power 1/T, the
  "power" transform of Prioritized Level Replay. With the defaults here the draw
  probability is in proportion to (p (1 - p))^(1/4): the learnability score p (1 - p)
  of Sampling For Learnability, flattened. A state never solved is drawn 0.14 times as
  often as one solved half the time; that floor comes from eps^(kappa t / T).

Only torch: no simulator is needed to use or test this.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SgsConfig:
    """Defaults: the paper's manipulation preset."""

    target: float = 0.5  # t, the success rate drawn most often
    concentration: float = 1.0  # kappa, how sharply the weight falls away from t
    floor: float = 1e-4  # epsilon
    temperature: float = 2.0  # T; the paper's implementation uses max(T, 1)
    history: int = 100  # H, outcomes remembered per state


def logits(success_rate: torch.Tensor, cfg: SgsConfig) -> torch.Tensor:
    """l_i above, already divided by the temperature."""
    p, eps, k, t = success_rate, cfg.floor, cfg.concentration, cfg.target
    w = (p + eps) ** (k * t) * (1.0 - p + eps) ** (k * (1.0 - t))
    return torch.log(w.clamp(min=eps) + eps) / max(cfg.temperature, 1.0)


class SuccessGuidedSampler:
    """Outcome histories for ``n`` states and draws among the ``allowed`` ones.

    ``uniform=True`` records outcomes the same way and draws every allowed state
    equally: the baseline, with the same bookkeeping and the same logs."""

    def __init__(self, n: int, cfg: SgsConfig | None = None, device: str = "cpu", uniform: bool = False,
                 allowed: torch.Tensor | None = None, generator: torch.Generator | None = None):
        self.cfg, self.uniform, self.generator = cfg or SgsConfig(), uniform, generator
        if self.cfg.history < 1:
            raise ValueError("history must be at least 1")
        self.allowed = torch.ones(n, dtype=torch.bool, device=device) if allowed is None else allowed.to(device=device, dtype=torch.bool)
        if not self.allowed.any():
            raise ValueError("no state of the pool is allowed")
        self._outcomes = torch.zeros(n, self.cfg.history, dtype=torch.bool, device=device)
        self._cursor = torch.zeros(n, dtype=torch.long, device=device)
        self.kept = torch.zeros(n, dtype=torch.long, device=device)  # outcomes in the window, at most H
        self.visits = torch.zeros(n, dtype=torch.long, device=device)  # outcomes ever recorded

    def __len__(self) -> int:
        return len(self.visits)

    def record(self, ids: torch.Tensor, success: torch.Tensor) -> None:
        """Append one outcome per entry of ``ids``; a state may appear several times, and
        its outcomes then go in the order given."""
        if len(ids) == 0:
            return
        h = self.cfg.history
        order = torch.argsort(ids, stable=True)
        ids, success = ids[order], success[order].bool()
        states, counts = torch.unique_consecutive(ids, return_counts=True)
        first = counts.cumsum(0) - counts  # where each state's outcomes begin in the sorted list
        rank = torch.arange(len(ids), device=ids.device) - first.repeat_interleave(counts)
        latest = rank >= counts.repeat_interleave(counts) - h  # more than H outcomes for one state at once: the last H stay
        self._outcomes[ids[latest], (self._cursor[ids] + rank)[latest] % h] = success[latest]
        self._cursor[states] = (self._cursor[states] + counts) % h
        self.kept[states] = (self.kept[states] + counts).clamp(max=h)
        self.visits[states] += counts

    def success_rate(self) -> torch.Tensor:
        """p_i: the mean of the outcomes kept; the target for a state with none (see the module's note)."""
        rate = self._outcomes.sum(dim=1) / self.kept.clamp(min=1)
        return torch.where(self.kept > 0, rate, torch.full_like(rate, self.cfg.target))

    def probabilities(self) -> torch.Tensor:
        if self.uniform:
            return self.allowed.float() / self.allowed.sum()
        scores = logits(self.success_rate(), self.cfg).masked_fill(~self.allowed, float("-inf"))
        return torch.softmax(scores, dim=0)

    def sample(self, count: int) -> torch.Tensor:
        return torch.multinomial(self.probabilities(), count, replacement=True, generator=self.generator)
