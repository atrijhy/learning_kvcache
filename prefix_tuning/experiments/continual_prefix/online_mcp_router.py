"""Select resident MemKV blocks using the online evaluation's MCP router."""

import argparse
import json
from pathlib import Path
import re
import sys

if __package__:
    from .online_rag_router import route_text, truncate_route_text
else:
    from online_rag_router import route_text, truncate_route_text


MOUNT_MEMORY_KV_TOOL = {
    "type": "function",
    "function": {
        "name": "mount_memory_kv",
        "description": (
            "Mount any subset (0, 1, 2, or more) of specialized parametric KV-cache skill modules "
            "from the MemKV MCP registry before solving the user's task. You decide both WHICH "
            "modules and HOW MANY modules to mount. Pass [] if none genuinely fit."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "modules": {
                    "type": "array",
                    "description": "List of 0 to 7 module IDs to mount (subset of c0..c6), or [] for none.",
                    "items": {
                        "type": "string",
                        "enum": ["c0", "c1", "c2", "c3", "c4", "c5", "c6"],
                    },
                },
                "reason": {
                    "type": "string",
                    "description": "One-sentence justification for why these specific modules (or none) fit this task.",
                },
            },
            "required": ["modules", "reason"],
        },
    },
}


def strip_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def parse_mcp_decision(resp: dict) -> tuple[list[int], str, bool]:
    msg = resp["choices"][0]["message"]
    valid = {f"c{i}": i for i in range(7)}

    def clean_mods(mods_raw) -> list[int]:
        if not isinstance(mods_raw, list):
            return []
        out = []
        for x in mods_raw:
            s = str(x).strip().lower()
            if s in valid:
                out.append(valid[s])
            elif s.isdigit() and int(s) in range(7):
                out.append(int(s))
        return sorted(set(out))

    # 1. Native tool_calls
    tcs = msg.get("tool_calls") or []
    for tc in tcs:
        fn = tc.get("function") or {}
        if fn.get("name") == "mount_memory_kv":
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if isinstance(args, dict):
                return clean_mods(args.get("modules", [])), str(args.get("reason", "")), True

    # 2. <tool_call> tag or JSON in content
    content = strip_think(msg.get("content") or "")
    for pat in [r"<tool_call>\s*(\{.*?\})\s*</tool_call>", r"(\{.*\})"]:
        m = re.search(pat, content, re.S)
        if m:
            try:
                obj = json.loads(m.group(1))
                if "arguments" in obj and isinstance(obj["arguments"], dict):
                    obj = obj["arguments"]
                if "modules" in obj:
                    return clean_mods(obj.get("modules", [])), str(obj.get("reason", "")), True
            except Exception:
                pass
    return [], f"PARSE_FALLBACK: {content[:120]}", False


def build_system_prompt(cards):
    catalog = "\n\n".join(
        f"[Skill {card['id']}: {card['skill_name']}]\n"
        f"- When to apply: {card['when_to_apply']}\n"
        f"- What works: {card['what_works']}\n"
        f"- What to avoid: {card['what_to_avoid']}\n"
        f"- Suggested workflow: {card['suggested_workflow']}"
        for card in cards
    )
    return (
        catalog + "\nChoose the 0 to 7 memory modules useful for the current user request. "
        "Use only the given current request and prior interaction. Respond with one call to "
        "mount_memory_kv after reasoning in this format:\n"
        '<tool_call>\n{"name":"mount_memory_kv","arguments":{"modules":["c1"],"reason":"..."}}\n'
        "</tool_call>\n" + json.dumps(MOUNT_MEMORY_KV_TOOL["function"])
    )


class OnlineMcpSelector:
    def __init__(self, llm, input_tokenizer, cards):
        self.llm = llm
        self.input_tokenizer = input_tokenizer
        self.tokenizer = llm.get_tokenizer()
        self.system = build_system_prompt(cards)

    def format_prompt(self, text):
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": text}]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )

    def select(self, payloads):
        from vllm import SamplingParams

        texts = [truncate_route_text(self.input_tokenizer, route_text(payload)) for payload in payloads]
        prompts = [self.format_prompt(text) for text in texts]
        outputs = self.llm.generate(prompts, SamplingParams(temperature=0, max_tokens=4096), use_tqdm=False)
        decisions = []
        for text, output in zip(texts, outputs, strict=True):
            reply = {"choices": [{"message": {"content": output.outputs[0].text}}]}
            modules, _, valid = parse_mcp_decision(reply)
            if not valid:
                retry = self.format_prompt(text + "\nEmit exactly one <tool_call> with a JSON object.")
                output = self.llm.generate(
                    [retry], SamplingParams(temperature=0, max_tokens=6144), use_tqdm=False,
                )[0]
                reply["choices"][0]["message"]["content"] = output.outputs[0].text
                modules, _, valid = parse_mcp_decision(reply)
            decisions.append({"modules": modules, "parse_ok": valid})
        return decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router-model", type=Path, required=True, help="Local Qwen3-4B base model directory")
    parser.add_argument("--input-tokenizer", type=Path, required=True, help="Local Qwen3-Embedding-0.6B tokenizer")
    parser.add_argument("--skill-cards", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM

    payload = json.load(sys.stdin)
    cards = json.loads(args.skill_cards.read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.input_tokenizer, local_files_only=True)
    llm = LLM(
        model=str(args.router_model), dtype="bfloat16", enable_prefix_caching=False,
        enforce_eager=True, max_model_len=10240, gpu_memory_utilization=0.78,
        max_num_seqs=32, disable_log_stats=True, generation_config="vllm",
    )
    selector = OnlineMcpSelector(llm, tokenizer, cards)
    json.dump(selector.select([payload])[0], sys.stdout)
    print()


if __name__ == "__main__":
    main()
