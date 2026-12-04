# Online MemKV RAG

The selector receives tool names, the current user request, and a short tail of visible conversation history. It clips these fields to 250, 1,550, and 550 characters, respectively, and limits the resulting text to 512 embedding tokens. The caller supplies messages visible at the time of selection.

Qwen3-Embedding-0.6B embeds that text using last-token pooling. The selector L2-normalizes the embedding and the seven precomputed experience-cluster centroids, then ranks them by cosine similarity. It selects exactly two clusters and returns their numeric IDs in ascending order. Each ID indexes a trained KV block already loaded by the answer model. The answer model receives the selected blocks as KV tensors. All three prefix composition variants use the same selector.

The BFCL caller runs selection for each new user turn. Tool calls and tool results within that turn retain its selected IDs. Each single-turn code task selects once. The experiment batches embedding requests and caches selections by the truncated router input.

To inspect the selection for a request, use a local embedding checkpoint and the experiment's trusted centroid artifact. The rows in the artifact's `centroids` array must correspond to block IDs 0 through 6.

```bash
python prefix_tuning/experiments/continual_prefix/online_rag_router.py \
  --embedding-model /path/to/Qwen3-Embedding-0.6B \
  --centroids /path/to/cluster_centroids_qwen3_emb06b.pt \
  < request.json
```

The input uses the OpenAI-style `messages` and optional `tools` fields. The command prints the same module-ID response shape as the evaluation router.
