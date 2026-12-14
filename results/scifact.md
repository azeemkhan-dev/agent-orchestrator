# Retrieval benchmark: BEIR/scifact (test)

- Documents: 5,183; judged queries: 300
- Embedding model: `BAAI/bge-small-en-v1.5`; BM25 k1=1.2, b=0.75
- Hybrid = RRF (k=60) over the top 100 of each retriever
- +rerank = `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder re-orders the top 20; the rest keep their first-stage order
- Commit: not committed; runtime 2957s

## All queries

| System | ndcg@10 | recall@10 | recall@100 | mrr@10 |
|---|---|---|---|---|
| bm25 | 0.6712 | 0.7905 | 0.8959 | 0.6399 |
| dense | 0.7215 | 0.8396 | 0.9550 | 0.6891 |
| hybrid | 0.7175 | 0.8437 | 0.9617 | 0.6852 |
| dense+rerank | 0.7057 | 0.8323 | 0.9550 | 0.6719 |
| hybrid+rerank | 0.7023 | 0.8394 | 0.9617 | 0.6674 |

hybrid vs dense on recall@10: 0.8396 -> 0.8437 (+0.5%)
hybrid vs dense on ndcg@10: 0.7215 -> 0.7175 (-0.5%)
dense+rerank vs dense on recall@10: 0.8396 -> 0.8323 (-0.9%)
dense+rerank vs dense on ndcg@10: 0.7215 -> 0.7057 (-2.2%)
hybrid+rerank vs dense on recall@10: 0.8396 -> 0.8394 (-0.0%)
hybrid+rerank vs dense on ndcg@10: 0.7215 -> 0.7023 (-2.6%)

## Queries with an acronym or ID (152 queries)

| System | ndcg@10 | recall@10 | recall@100 | mrr@10 |
|---|---|---|---|---|
| bm25 | 0.6765 | 0.8007 | 0.8912 | 0.6443 |
| dense | 0.7150 | 0.8353 | 0.9539 | 0.6838 |
| hybrid | 0.7079 | 0.8485 | 0.9605 | 0.6693 |
| dense+rerank | 0.6984 | 0.8276 | 0.9539 | 0.6642 |
| hybrid+rerank | 0.6824 | 0.8055 | 0.9605 | 0.6530 |

hybrid vs dense on recall@10: 0.8353 -> 0.8485 (+1.6%)
hybrid vs dense on ndcg@10: 0.7150 -> 0.7079 (-1.0%)
dense+rerank vs dense on recall@10: 0.8353 -> 0.8276 (-0.9%)
dense+rerank vs dense on ndcg@10: 0.7150 -> 0.6984 (-2.3%)
hybrid+rerank vs dense on recall@10: 0.8353 -> 0.8055 (-3.6%)
hybrid+rerank vs dense on ndcg@10: 0.7150 -> 0.6824 (-4.6%)
