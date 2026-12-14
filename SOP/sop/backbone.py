import json
import time
from dataclasses import asdict
from .interfaces import Generator
from .resources import OperationFailed, LimitExceeded
from .types import canonical


SYSTEM = """You generate candidate plans for Shared Obligation Planning. Output exactly one JSON object with key plans. Each plan has skeleton, requirements, utility and compatibility. Each requirement has id, interface, parameters, output_schema, acceptance, predecessors, scope and extraction. Use only declared read-only tools. Bind missing values by {\"$ref\":\"requirement_id\",\"path\":[...]} or {\"$context\":[...]}. Use explicit acyclic dependencies; never invent tool outputs. Use JSON Schema draft 2020-12. Acceptance is a deterministic predicate: op schema; all/any with args; not with arg; exists with value; eq/ne/lt/le/gt/ge/in/contains/subset with left and right. An operand is {\"literal\":value} or {\"source\":\"result|context|parameters|predecessors|provenance\",\"path\":[...]}. Predecessor paths begin with the requirement ID. Encode every observable task constraint in acceptance. Extraction may contain path, filter (predicate over result and parameters), select (array index), project (mapping output keys to paths). Projection interfaces return a common retrieval artifact, excluding projected_parameters from execution bindings; use extraction to select the requested result. The skeleton must be executable using certified requirement references. Do not use hidden evaluation labels. Utility and compatibility are estimates, not evaluator results. Return at most the requested number of structurally distinct plans. No markdown."""


class QwenGenerator(Generator):
    def __init__(self, config):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.c = config["backbone"]
        self.tokenizer = AutoTokenizer.from_pretrained(self.c["name"], revision=self.c["revision"])
        self.model = AutoModelForCausalLM.from_pretrained(self.c["name"], revision=self.c["revision"], torch_dtype=getattr(torch, self.c["dtype"]), device_map=self.c["device_map"])
        self.model.eval().requires_grad_(False)
        self.config = config

    def cost_bound(self, config):
        c, r = config["backbone"], config["resources"]
        return r["alpha"] * ((c["max_input_tokens"] + r["output_weight"] * c["max_new_tokens"]) / r["n_ref"] + r["discovery_seconds"] / r["time_ref"])

    def generate(self, state, expansion, tools, max_plans, meter):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        c = self.c
        payload = {"goal": state.goal, "context": state.context, "expansion": expansion, "tools": [asdict(t) for t in tools.values() if t.read_only], "existing_plans": [asdict(p) for p in state.plans.values()], "max_plans": max_plans}
        prompt = self.tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": canonical(payload)}], tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        n = inputs["input_ids"].shape[1]
        if n > c["max_input_tokens"]:
            raise OperationFailed("Prompt exceeds enforceable input cap")
        meter.tokens(inputs=n)
        class Account(StoppingCriteria):
            def __init__(self):
                self.count = 0
            def __call__(self, input_ids, scores, **kwargs):
                count = input_ids.shape[1] - n
                meter.tokens(outputs=count - self.count)
                self.count = count
                return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        accounting = Account()
        old_deadline = meter.deadline
        meter.deadline = min(old_deadline, time.monotonic() + self.config["resources"]["discovery_seconds"])
        try:
            meter.arm()
            with torch.inference_mode():
                outputs = self.model.generate(**inputs.to(self.model.get_input_embeddings().weight.device), do_sample=True, temperature=c["temperature"], top_p=c["top_p"], max_new_tokens=c["max_new_tokens"], stopping_criteria=StoppingCriteriaList([accounting]), pad_token_id=self.tokenizer.eos_token_id)
            if outputs.is_cuda:
                torch.cuda.synchronize(outputs.device)
            meter.tokens(outputs=outputs.shape[1] - n - accounting.count)
        finally:
            meter.deadline = old_deadline
            meter.arm()
        text = self.tokenizer.decode(outputs[0, n:], skip_special_tokens=True)
        try:
            plans = json.loads(text)["plans"]
        except (ValueError, KeyError, TypeError) as e:
            raise OperationFailed("Invalid generator JSON") from e
        if not isinstance(plans, list) or len(plans) > max_plans:
            raise OperationFailed("Invalid discovery batch")
        return plans
