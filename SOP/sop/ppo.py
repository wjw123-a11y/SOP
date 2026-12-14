from dataclasses import dataclass
import random
import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_


@dataclass
class Sample:
    observation: object
    action: tuple
    old_logp: float
    advantage: float
    target: float


def advantages(trajectory, gamma=1.0, lam=0.95):
    samples = []
    terminal_cost = 0.0
    next_value = 0.0
    gae = 0.0
    for t in reversed(trajectory):
        if t.action is None:
            terminal_cost += t.reward
            continue
        reward = t.reward + terminal_cost
        terminal_cost = 0.0
        delta = reward + gamma * next_value - t.old_value
        gae = delta + gamma * lam * gae
        samples.append(Sample(t.observation, t.action, t.old_logp, gae, gae + t.old_value))
        next_value = t.old_value
    return list(reversed(samples))


class PPO:
    def __init__(self, policy, config):
        self.policy = policy
        self.c = config["ppo"]
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=self.c["learning_rate"])

    def update(self, episodes):
        samples = [s for e in episodes for s in advantages(e.trajectory, self.c["gamma"], self.c["gae_lambda"])]
        if not samples:
            raise ValueError("No sampled actions")
        device = next(self.policy.parameters()).device
        all_adv = torch.tensor([x.advantage for x in samples], dtype=torch.float32, device=device)
        all_adv = (all_adv - all_adv.mean()) / (all_adv.std(unbiased=False) + 1e-8)
        metrics = []
        for _ in range(self.c["epochs"]):
            indices = torch.randperm(len(samples)).tolist()
            for start in range(0, len(indices), self.c["minibatch_size"]):
                idx = indices[start:start + self.c["minibatch_size"]]
                results = [self.policy.evaluate(samples[i].observation, samples[i].action) for i in idx]
                lp, v, entropy = (torch.stack(x) for x in zip(*results))
                old = torch.tensor([samples[i].old_logp for i in idx], device=device)
                target = torch.tensor([samples[i].target for i in idx], device=device)
                adv = all_adv[idx]
                ratio = (lp - old).exp()
                clipped = ratio.clamp(1 - self.c["clip"], 1 + self.c["clip"])
                actor = -torch.minimum(ratio * adv, clipped * adv).mean()
                critic = (v - target).square().mean()
                ent = entropy.mean()
                loss = actor + self.c["value_coef"] * critic - self.c["entropy_coef"] * ent
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite PPO loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                clip_grad_norm_(self.policy.parameters(), self.c["max_grad_norm"], error_if_nonfinite=True)
                self.optimizer.step()
                metrics.append([float(actor.detach()), float(critic.detach()), float(ent.detach()), float(loss.detach())])
        return dict(zip(("policy_loss", "value_loss", "entropy", "loss"), np.mean(metrics, axis=0).tolist()))

    def save(self, path, config, update):
        torch.save({"policy": self.policy.state_dict(), "optimizer": self.optimizer.state_dict(), "config": config, "update": update, "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [], "python_rng": random.getstate()}, path)

    def load(self, path):
        data = torch.load(path, map_location="cpu", weights_only=False)
        self.policy.load_state_dict(data["policy"])
        self.optimizer.load_state_dict(data["optimizer"])
        torch.set_rng_state(data["torch_rng"])
        if torch.cuda.is_available() and data["cuda_rng"]:
            torch.cuda.set_rng_state_all(data["cuda_rng"])
        random.setstate(data["python_rng"])
        return data["update"]
