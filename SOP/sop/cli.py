import argparse
import importlib
import json
import random
from pathlib import Path
import numpy as np
import torch
from .config import load_config
from .policy import SOPPolicy
from .backbone import QwenGenerator
from .planner import SOPPlanner
from .ppo import PPO


def resolve_factory(path):
    module, name = path.split(":", 1)
    return getattr(importlib.import_module(module), name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "evaluate"])
    p.add_argument("--config", default="configs/sop.yaml")
    p.add_argument("--environment", required=True)
    p.add_argument("--generator")
    p.add_argument("--tasks", required=True)
    p.add_argument("--checkpoint", default="checkpoints/sop.pt")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--updates", type=int, default=100)
    p.add_argument("--device", default="cpu")
    p.add_argument("--budget", type=float)
    args = p.parse_args()
    config = load_config(args.config)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_num_threads(1)
    tasks = [json.loads(line) for line in Path(args.tasks).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not tasks:
        raise ValueError("Empty task set")
    policy = SOPPolicy(config).to(args.device)
    generator = resolve_factory(args.generator)(config) if args.generator else QwenGenerator(config)
    planner = SOPPlanner(config, resolve_factory(args.environment)(config), generator, policy)
    trainer = PPO(policy, config)
    start = 0
    if args.mode == "evaluate" or args.resume:
        start = trainer.load(args.checkpoint)
    if args.mode == "evaluate":
        policy.eval()
        for i, task in enumerate(tasks):
            episode = planner.run(task, args.budget, deterministic=True)
            print(json.dumps({"task": i, "success": episode.success, "reward": episode.reward, "remaining_budget": episode.remaining_budget, "outcome": episode.outcome}, ensure_ascii=False, default=str), flush=True)
        return
    policy.train()
    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    for update in range(start, start + args.updates):
        episodes = []
        transitions = 0
        empty = 0
        while transitions < config["ppo"]["rollout_size"]:
            e = planner.run(random.choice(tasks), args.budget)
            episodes.append(e)
            n = sum(t.action is not None for t in e.trajectory)
            transitions += n
            empty = empty + 1 if not n else 0
            if empty >= 32:
                raise RuntimeError("No admissible actions in 32 consecutive episodes")
        report = trainer.update(episodes)
        report.update({"update": update + 1, "transitions": transitions, "episodes": len(episodes), "mean_reward": sum(e.reward for e in episodes) / len(episodes), "success_rate": sum(e.success for e in episodes) / len(episodes)})
        print(json.dumps(report), flush=True)
        trainer.save(args.checkpoint, config, update + 1)


if __name__ == "__main__":
    main()
