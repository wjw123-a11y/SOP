from dataclasses import dataclass
import hashlib
import math
import re
import torch
from torch import nn
from torch.distributions import Categorical
from .types import OPS, canonical


def semantic(value, dim):
    vector = [0.0] * dim
    for word in re.findall(r"\w+|[^\w\s]", canonical(value).lower()):
        digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
        index = int.from_bytes(digest, "little")
        vector[index % dim] += 1.0 if (index >> 63) else -1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def ratio(a, b):
    return a / max(1, b)


@dataclass
class GraphInput:
    obligations: torch.Tensor
    plans: torch.Tensor
    incidence: torch.Tensor
    edges: torch.Tensor
    global_features: torch.Tensor
    proposals: dict
    operation_mask: torch.Tensor


class FeatureBuilder:
    def __init__(self, config):
        self.dim = config["policy"]["semantic_dim"]
        self.budget = config["resources"]["budget"]

    def build(self, state, graph, proposals, budget):
        d = self.dim
        plan_ids = list(state.plans)
        obligations = []
        plans = []
        incidence = []
        edge = []
        for o in state.obligations:
            members = set(o.members)
            ready = members & state.frontier
            reqs = [state.requirements[r] for r in o.members]
            cost = graph.resolve_bound(state, o) or 0.0
            hit = sum(any(a.interface == r.interface for a in state.artifacts.values()) for r in reqs)
            obligations.append(semantic(o.request, d) + [math.log1p(len(members)), ratio(len(ready), len(members)), float(ready == members), math.log1p(len({r.plan for r in reqs})), cost / self.budget, ratio(hit, len(members)), ratio(sum(len(set(r.predecessors) & state.satisfied) for r in reqs), sum(len(r.predecessors) for r in reqs)), float(graph.construct(state, o.members, grounded=True) is not None)])
        for pi, pid in enumerate(plan_ids):
            p = state.plans[pid]
            reqs = set(p.requirements)
            outstanding = reqs - state.satisfied
            plans.append(semantic(p.skeleton, d) + [math.log1p(len(reqs)), math.log1p(len(outstanding)), ratio(len(reqs & state.satisfied), len(reqs)), ratio(len(reqs & state.frontier), len(outstanding)), float(not outstanding), float(graph.env.estimate_utility(p, state.context)), float(graph.env.estimate_compatibility(p, state.context)), math.log1p(sum(len(state.requirements[r].predecessors) for r in reqs))])
            for oi, o in enumerate(state.obligations):
                associated = reqs.intersection(o.members)
                if not associated:
                    continue
                incidence.append([oi, pi])
                rs = [state.requirements[r] for r in sorted(associated)]
                edge.append(semantic([r.parameters for r in rs], d) + [math.log1p(len(associated)), ratio(len(associated), len(o.members)), ratio(len(associated & state.frontier), len(associated)), ratio(sum(len(set(r.predecessors) & state.satisfied) for r in rs), sum(len(r.predecessors) for r in rs))])
        global_features = semantic(state.goal, d) + semantic(state.context, d) + [budget / self.budget, math.log1p(len(state.plans)), math.log1p(len(state.obligations)), math.log1p(len(state.artifacts)), math.log1p(len(state.satisfied)), math.log1p(len(state.frontier)), math.log1p(state.discovery_count), ratio(len(state.satisfied), len(state.requirements))]
        encoded = {}
        for k in OPS:
            encoded[k] = []
            for p in proposals[k]:
                oi, pi, groups = [], [], []
                if k == "discover":
                    if isinstance(p.argument, dict) and p.argument.get("plan") in plan_ids:
                        pi = [plan_ids.index(p.argument["plan"])]
                elif k == "merge":
                    oi = list(p.argument)
                elif k == "split":
                    oi = [p.argument[0]]
                    groups = [semantic([state.requirements[r].parameters for r in group], d) + [math.log1p(len(group)), ratio(len(set(group) & state.frontier), len(group))] for group in p.argument[1]]
                elif k == "resolve":
                    oi = [p.argument]
                elif k == "commit":
                    pi = [plan_ids.index(p.argument)]
                affected = [r for i in oi for r in state.obligations[i].members]
                if affected:
                    pi = sorted(set(pi) | {plan_ids.index(state.requirements[r].plan) for r in affected})
                arg_semantic = semantic(p.argument if k == "discover" else [state.obligations[i].request for i in oi] if oi else [state.plans[plan_ids[i]].skeleton for i in pi], d)
                extra = arg_semantic + [p.limit / self.budget, math.log1p(len(oi)), math.log1p(len(pi)), math.log1p(len(affected)), ratio(len(set(affected) & state.frontier), len(affected)), math.log1p(len(groups))]
                encoded[k].append((oi, pi, torch.tensor(extra, dtype=torch.float32), torch.tensor(groups, dtype=torch.float32).reshape(-1, d + 2)))
        return GraphInput(torch.tensor(obligations, dtype=torch.float32).reshape(-1, d + 8), torch.tensor(plans, dtype=torch.float32).reshape(-1, d + 8), torch.tensor(incidence, dtype=torch.long).reshape(-1, 2), torch.tensor(edge, dtype=torch.float32).reshape(-1, d + 4), torch.tensor(global_features, dtype=torch.float32), encoded, torch.tensor([bool(proposals[k]) for k in OPS], dtype=torch.bool))


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, c))


class IncidenceLayer(nn.Module):
    def __init__(self, hidden, edge_dim):
        super().__init__()
        self.p_to_o = mlp(hidden + edge_dim, hidden, hidden)
        self.o_to_p = mlp(hidden + edge_dim, hidden, hidden)
        self.update_o = mlp(2 * hidden, hidden, hidden)
        self.update_p = mlp(2 * hidden, hidden, hidden)
        self.norm_o = nn.LayerNorm(hidden)
        self.norm_p = nn.LayerNorm(hidden)

    def forward(self, o, p, index, edges):
        om = torch.zeros_like(o)
        pm = torch.zeros_like(p)
        if index.numel():
            oi, pi = index.T
            om.index_add_(0, oi, self.p_to_o(torch.cat([p[pi], edges], -1)))
            pm.index_add_(0, pi, self.o_to_p(torch.cat([o[oi], edges], -1)))
        return self.norm_o(o + self.update_o(torch.cat([o, om], -1))), self.norm_p(p + self.update_p(torch.cat([p, pm], -1)))


class SOPPolicy(nn.Module):
    def __init__(self, config):
        super().__init__()
        h = self.hidden = config["policy"]["hidden_dim"]
        d = config["policy"]["semantic_dim"]
        self.obligation_encoder = mlp(d + 8, h, h)
        self.plan_encoder = mlp(d + 8, h, h)
        self.layers = nn.ModuleList(IncidenceLayer(h, d + 4) for _ in range(config["policy"]["incidence_layers"]))
        self.global_encoder = mlp(4 * h + 2 * d + 8, h, h)
        self.operation_head = nn.Linear(h, len(OPS))
        self.value_head = mlp(h, h, 1)
        self.group_encoder = mlp(d + 2, h, h)
        self.arg_heads = nn.ModuleDict({k: mlp(6 * h + d + 6, h, 1) for k in OPS})

    def pool(self, x):
        if x.shape[0] == 0:
            z = x.new_zeros(self.hidden)
            return torch.cat([z, z])
        return torch.cat([x.mean(0), x.max(0).values])

    def forward(self, x):
        device = next(self.parameters()).device
        o = self.obligation_encoder(x.obligations.to(device))
        p = self.plan_encoder(x.plans.to(device))
        index, edges = x.incidence.to(device), x.edges.to(device)
        for layer in self.layers:
            o, p = layer(o, p, index, edges)
        h = self.global_encoder(torch.cat([self.pool(o), self.pool(p), x.global_features.to(device)]))
        logits = self.operation_head(h).masked_fill(~x.operation_mask.to(device), -torch.inf)
        argument_logits = {}
        for k in OPS:
            args = []
            for oi, pi, extra, groups in x.proposals[k]:
                opool = self.pool(o[oi])
                ppool = self.pool(p[pi])
                group = self.group_encoder(groups.to(device))
                g = group.mean(0) if len(group) else h.new_zeros(self.hidden)
                args.append(torch.cat([h, opool, ppool, extra.to(device), g]))
            if args:
                argument_logits[k] = self.arg_heads[k](torch.stack(args)).squeeze(-1)
        return logits, argument_logits, self.value_head(h).squeeze(-1)

    def sample(self, x, deterministic=False):
        logits, args, value = self(x)
        if not args:
            raise ValueError("Empty action set")
        op = Categorical(logits=logits)
        k = logits.argmax() if deterministic else op.sample()
        arg = Categorical(logits=args[OPS[int(k)]])
        u = args[OPS[int(k)]].argmax() if deterministic else arg.sample()
        return int(k), int(u), op.log_prob(k) + arg.log_prob(u), value

    def evaluate(self, x, action):
        logits, args, value = self(x)
        k, u = action
        op = Categorical(logits=logits)
        arg = Categorical(logits=args[OPS[k]])
        logp = op.log_prob(logits.new_tensor(k, dtype=torch.long)) + arg.log_prob(logits.new_tensor(u, dtype=torch.long))
        entropy = op.entropy() + sum(op.probs[i] * Categorical(logits=args[name]).entropy() for i, name in enumerate(OPS) if name in args)
        return logp, value, entropy
