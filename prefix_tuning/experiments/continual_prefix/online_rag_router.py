"""Select resident MemKV blocks using the online evaluation's RAG policy."""

import argparse
import json
from pathlib import Path
import sys


def route_text(payload):
    messages = []
    for message in payload.get("messages", []):
        content = message.get("content") or ""
        if isinstance(content, list):
            content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
        if message.get("tool_calls"):
            content += " " + json.dumps(message["tool_calls"], ensure_ascii=False)
        if content:
            messages.append((message["role"], content))

    user_index = max((i for i, (role, _) in enumerate(messages) if role == "user"), default=-1)
    if user_index < 0:
        raise ValueError("Routing requires a visible user message")
    current = messages[user_index][1]
    history = "\n".join(f"{role}: {content}" for i, (role, content) in enumerate(messages) if i != user_index)
    tools = ", ".join(str(tool.get("function", tool).get("name", "")) for tool in payload.get("tools", []))
    return f"Tools: {tools[:250]}\nUser request: {current[:1550]}\nPrior interaction: {history[-550:]}"


def truncate_route_text(tokenizer, text):
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) > 512:
        return tokenizer.decode(tokens[:512], skip_special_tokens=True)
    return text


class OnlineRagSelector:
    def __init__(self, model_path, centroids_path, device="cuda"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True, dtype=torch.float32).to(device).eval()
        self.device = device
        # The experiment's local centroid artifact stores a NumPy array.
        stored = torch.load(centroids_path, map_location="cpu", weights_only=False)
        centers = torch.as_tensor(stored["centroids"], device=device)
        if centers.ndim != 2 or centers.shape[0] != 7:
            raise ValueError("Expected one centroid for each of the seven resident KV blocks")
        self.centers = torch.nn.functional.normalize(centers)

    def select_texts(self, texts):
        import torch

        with torch.inference_mode():
            inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
            inputs = inputs.to(self.device)
            # Left padding makes the last position the last real token for every row.
            embeddings = self.model(**inputs).last_hidden_state[:, -1].float()
            similarities = torch.nn.functional.normalize(embeddings) @ self.centers.T
            return [sorted(row) for row in similarities.topk(2).indices.tolist()]

    def select(self, payload):
        text = truncate_route_text(self.tokenizer, route_text(payload))
        return self.select_texts([text])[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-model", type=Path, required=True, help="Local Qwen3-Embedding-0.6B directory")
    parser.add_argument("--centroids", type=Path, required=True, help="Trusted local centroid artifact")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    payload = json.load(sys.stdin)
    selector = OnlineRagSelector(args.embedding_model, args.centroids, args.device)
    json.dump({"modules": selector.select(payload), "parse_ok": True}, sys.stdout)
    print()


if __name__ == "__main__":
    main()
