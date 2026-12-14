from pathlib import Path
import yaml


def load_config(path):
    with Path(path).open(encoding="utf-8") as f:
        c = yaml.safe_load(f)
    r = c["resources"]
    for k in ("budget", "alpha", "beta", "n_ref", "m_ref", "time_ref", "output_weight", "episode_seconds", "preparation_limit", "inference_limit", "maintenance_limit", "discovery_seconds", "tool_seconds", "commit_seconds", "max_tool_calls", "guard_seconds"):
        if r[k] <= 0:
            raise ValueError(k)
    if r["eta"] < 0 or c["ppo"]["gamma"] != 1:
        raise ValueError("Invalid reward configuration")
    if not 1 <= c["planning"]["max_plans_per_discovery"] <= 4:
        raise ValueError("Invalid discovery limit")
    if set(c["planning"]["proposal_limits"]) != {"discover", "merge", "split", "resolve", "commit"} or any(not 1 <= x <= 16 for x in c["planning"]["proposal_limits"].values()):
        raise ValueError("Invalid proposal limits")
    return c
