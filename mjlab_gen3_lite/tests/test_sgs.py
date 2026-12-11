"""The sampler and the reset bank's bookkeeping. CPU only, no simulator."""

import math

import numpy as np
import pytest
import torch

from mjlab_gen3_lite import bank as bank_module
from mjlab_gen3_lite.bank import FAMILIES, Bank, BankConfig
from mjlab_gen3_lite.sgs import SgsConfig, SuccessGuidedSampler, logits

# The project page's table for the paper's manipulation preset (https://sgs-rl.github.io/,
# read 11 Dec 2026): successes of 64 trials, and the weight relative to the peak.
PROJECT_PAGE = [(0, 0.14), (9, 0.83), (27, 0.99), (51, 0.90), (52, 0.88), (57, 0.79), (59, 0.73)]


def test_the_weight_curve_is_the_one_on_the_papers_project_page():
    cfg = SgsConfig()
    assert (cfg.target, cfg.concentration, cfg.floor, cfg.temperature, cfg.history) == (0.5, 1.0, 1e-4, 2.0, 100)
    rates = torch.tensor([s / 64 for s, _ in PROJECT_PAGE] + [0.5], dtype=torch.float64)
    mass = torch.exp(logits(rates, cfg))
    relative = (mass[:-1] / mass[-1]).tolist()
    for (successes, published), ours in zip(PROJECT_PAGE, relative, strict=True):
        assert round(ours, 2) == pytest.approx(published, abs=0.0051), (successes, ours)
    # a temperature under one is raised to one (appendix B.2)
    assert torch.allclose(logits(rates, SgsConfig(temperature=0.5)), logits(rates, SgsConfig(temperature=1.0)))


def isaac_lab_beta_score(rate: float, target: float, kappa: float) -> float:
    """``beta_sampling_score`` of isaaclab.envs.reset.sampling_scores (branch main, read
    11 Dec 2026), for a target strictly between 0 and 1: the bump, scaled to 1 at its peak."""
    if rate in (0.0, 1.0):
        return 0.0
    log_score = target * math.log(rate / target) + (1.0 - target) * math.log((1.0 - rate) / (1.0 - target))
    return math.exp(min(0.0, kappa * log_score))


def test_the_bump_is_the_one_in_isaac_labs_reset_sampler():
    """Public code whose documentation credits one of the paper's authors. Without the
    floor and the temperature the two are the same curve; with this module's defaults
    the draw probability is that curve to the power 1/T."""
    rates = torch.linspace(0.05, 0.95, 19, dtype=torch.float64)
    for target, kappa in ((0.5, 1.0), (0.5, 2.0), (0.66, 5.0)):
        bare = SgsConfig(target=target, concentration=kappa, floor=1e-12, temperature=1.0)
        mass = torch.exp(logits(torch.cat([rates, torch.tensor([target], dtype=torch.float64)]), bare))
        theirs = torch.tensor([isaac_lab_beta_score(r, target, kappa) for r in rates.tolist()], dtype=torch.float64)
        torch.testing.assert_close(mass[:-1] / mass[-1], theirs, atol=1e-9, rtol=1e-9)
    cfg = SgsConfig()
    mass = torch.exp(logits(torch.cat([rates, torch.tensor([cfg.target], dtype=torch.float64)]), cfg))
    theirs = torch.tensor([isaac_lab_beta_score(r, cfg.target, cfg.concentration) for r in rates.tolist()], dtype=torch.float64)
    torch.testing.assert_close(mass[:-1] / mass[-1], theirs ** (1.0 / cfg.temperature), atol=1e-3, rtol=0)


def test_a_state_keeps_its_last_outcomes_in_order_however_they_arrive():
    sampler = SuccessGuidedSampler(3, SgsConfig(history=4))
    sampler.record(torch.tensor([0, 0, 0]), torch.tensor([True, True, False]))
    assert sampler.success_rate()[0].item() == pytest.approx(2 / 3) and sampler.kept.tolist() == [3, 0, 0]
    sampler.record(torch.tensor([1, 0, 0, 1]), torch.tensor([True, False, False, False]))  # state 0: T T F F F -> last four
    assert sampler.success_rate()[:2].tolist() == pytest.approx([1 / 4, 1 / 2])
    sampler.record(torch.tensor([0] * 9), torch.tensor([False] * 5 + [True] * 4))  # nine at once into a window of four
    assert sampler.success_rate()[0].item() == 1.0 and sampler.visits.tolist() == [14, 2, 0] and sampler.kept.tolist() == [4, 2, 0]
    sampler.record(torch.tensor([0]), torch.tensor([False]))
    assert sampler.success_rate()[0].item() == pytest.approx(3 / 4)
    sampler.record(torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.bool))  # nothing ended this step
    assert sampler.visits.tolist() == [15, 2, 0]


def test_states_half_solved_are_drawn_most_and_untried_ones_as_often():
    sampler = SuccessGuidedSampler(5, SgsConfig(history=10), generator=torch.Generator().manual_seed(0))
    for state, successes in ((0, 0), (1, 5), (2, 10), (3, 2)):
        sampler.record(torch.full((10,), state), torch.arange(10) < successes)
    p = sampler.probabilities()
    assert p.sum().item() == pytest.approx(1.0)
    assert p[1] == pytest.approx(p[4].item())  # state 4 has no outcome yet: it counts as at the target
    assert p[1] > p[3] > p[0] and p[0] == pytest.approx(p[2].item(), rel=1e-4)  # never and always solved: the same, and not zero
    assert p[0] / p[1] == pytest.approx(0.142, abs=0.002)
    drawn = torch.bincount(sampler.sample(40_000), minlength=5) / 40_000
    assert torch.allclose(drawn, p, atol=0.01)


def test_the_uniform_baseline_keeps_the_same_books_and_only_draws_what_is_allowed():
    allowed = torch.tensor([True, True, False, True])
    sampler = SuccessGuidedSampler(4, uniform=True, allowed=allowed, generator=torch.Generator().manual_seed(0))
    sampler.record(torch.tensor([0, 0, 1]), torch.tensor([True, True, False]))
    assert sampler.probabilities().tolist() == pytest.approx([1 / 3, 1 / 3, 0.0, 1 / 3]) and sampler.success_rate()[0] == 1.0
    assert set(sampler.sample(500).tolist()) == {0, 1, 3}
    guided = SuccessGuidedSampler(4, allowed=allowed)
    assert guided.probabilities()[2] == 0.0 and guided.probabilities().sum().item() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="no state"):
        SuccessGuidedSampler(2, allowed=torch.tensor([False, False]))


SCENE = {"shelf": [0.32, 0.24, 0.04]}


def bank_file(tmp_path, per_family=6):
    states = {name: {"joints": np.full((per_family, 10), i + np.arange(per_family)[:, None] / 100, dtype=np.float32),
                     "object_pose": np.zeros((per_family, 7), dtype=np.float32), "closed": np.full(per_family, name in ("grasp", "near_goal"))}
              for i, name in enumerate(FAMILIES)}
    path = tmp_path / "bank.npz"
    bank_module.save(path, SCENE, states)
    return str(path)


def test_the_pool_takes_the_same_states_of_each_family_whatever_may_be_drawn(tmp_path):
    path = bank_file(tmp_path)
    everything = Bank(BankConfig(path=path, size=8), num_envs=16, device="cpu", scene=SCENE)
    start_only = Bank(BankConfig(path=path, size=8, families=("start",), sampler="uniform"), num_envs=16, device="cpu", scene=SCENE)
    assert len(everything) == len(start_only) == 8 and torch.equal(everything.joints, start_only.joints)
    assert everything.family.tolist() == [0, 0, 1, 1, 2, 2, 3, 3] and everything.closed.tolist() == [False] * 4 + [True] * 4
    assert everything.joints[:, 0].tolist() == pytest.approx([0.0, 0.01, 1.0, 1.01, 2.0, 2.01, 3.0, 3.01])  # the first of each family
    assert set(start_only.draw(torch.arange(16)).tolist()) <= {0, 1}
    assert len(Bank(BankConfig(path=path), num_envs=16, device="cpu", scene=SCENE)) == 4  # size 0: a quarter of the environments
    held_out = Bank(BankConfig(path=path, size=8, skip=4), num_envs=16, device="cpu", scene=SCENE)  # the last two of each family
    assert held_out.joints[:, 0].tolist() == pytest.approx([0.04, 0.05, 1.04, 1.05, 2.04, 2.05, 3.04, 3.05])
    for cfg, error, message in (
        (BankConfig(path=path, size=40), ValueError, "needs 10"),
        (BankConfig(path=path, size=8, skip=5), ValueError, "after the first 5"),
        (BankConfig(path=path, families=("start", "hovering")), ValueError, "choose from"),
        (BankConfig(path=path, sampler="plr"), ValueError, "'sgs' or 'uniform'"),
        (BankConfig(path=str(tmp_path / "missing.npz")), FileNotFoundError, "reset_states --bank"),
    ):
        with pytest.raises(error, match=message):
            Bank(cfg, num_envs=16, device="cpu", scene=SCENE)
    with pytest.raises(ValueError, match="different scene"):
        Bank(BankConfig(path=path, size=8), num_envs=16, device="cpu", scene={"shelf": [0.3, 0.2, 0.04]})


def test_outcomes_go_to_the_state_an_episode_started_from_and_the_draws_follow(tmp_path):
    chance = torch.Generator().manual_seed(1)
    bank = Bank(BankConfig(path=bank_file(tmp_path), size=8, sgs=SgsConfig(history=1000)), num_envs=400, device="cpu", scene=SCENE,
                generator=torch.Generator().manual_seed(0))
    envs = torch.arange(400)
    bank.finish(envs, torch.ones(400, dtype=torch.bool))  # before any episode has started: nothing to record
    assert bank.sampler.visits.sum() == 0 and bank.stats()["untried"] == 1.0
    for _ in range(12):
        state = bank.draw(envs)
        assert torch.equal(bank.assigned, state)
        family = bank.family[state]  # the policy always solves near_goal, never start, and half of the rest
        bank.finish(envs, (family == 3) | ((family == 1) | (family == 2)) & (torch.rand(400, generator=chance) < 0.5))
    stats = bank.stats()
    assert stats["success_near_goal"] == 1.0 and stats["success_start"] == 0.0 and 0.45 < stats["success_grasp"] < 0.55
    shares = [stats[f"share_{name}"] for name in FAMILIES]
    assert sum(shares) == pytest.approx(1.0) and stats["untried"] == 0.0 and stats["median_visits"] > 100
    assert shares[1] > 0.35 and shares[2] > 0.35 and 0.04 < shares[0] < 0.10 and 0.04 < shares[3] < 0.10
    assert 4.0 < stats["effective_states"] < 8.0  # of 8: the draws lean on the four half-solved states
    part = envs[:7]
    before = bank.sampler.visits.sum().item()
    bank.finish(part, torch.zeros(7, dtype=torch.bool))  # only some environments end at a time
    assert bank.sampler.visits.sum().item() == before + 7
    # An episode that did not get its full time is left out, whatever it ended in.
    whole = torch.tensor([True, False, True, False, False, False, False])
    rate = bank.sampler.success_rate().clone()
    bank.finish(part, torch.ones(7, dtype=torch.bool), valid=whole)
    assert bank.sampler.visits.sum().item() == before + 9
    changed = (bank.sampler.success_rate() != rate).nonzero().squeeze(-1).tolist()
    assert set(changed) <= set(bank.assigned[part[whole]].tolist()) and len(changed) >= 1
