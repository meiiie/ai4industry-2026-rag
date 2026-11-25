# Retrieval & Ranking Subsystem (`src/indrag/retrieval/`)

## Ownership
- `tokenizer.py`: `IndustrialTokenizer` preserving IP/CIDR (`192.168.10.0/26`), protocols (`RS-485`, `4-20mA`, `TCP/502`), error hex (`0x80070005`), PLC SKUs (`S7-1200`), standards (`IEC-62443`), plus VI-EN technical synonym expansion.
- `bm25_index.py` + `vector_store.py` + `embeddings.py`: lexical (`bm25s`), dense (`FAISS IndexFlatIP` + SQLite), and `BAAI/bge-m3` native learned sparse (`sparse_index.json`) storage with lazy PyTorch loading and `.unload()` VRAM release.
- `reranker.py`: `BaseReranker` boundary supporting `none`, `fastembed` (`BAAI/bge-reranker-v2-m3-int8`), `torch_cross_encoder` (`BAAI/bge-reranker-v2-m3` CUDA FP16 with `.unload()`), `http_rerank` (TEI/vLLM), and `d1_systemone` (`LiquidAI/d1-2B` `/v1/systemone` fanout/cascade/pairwise).
- `choice_aware.py` + `hybrid_retriever.py`: Choice-Aware query expansion, 3-way RRF + exact code bonus, reranking, CRAG relevance filtering, Parent expansion, and Two-Phase `retrieve_batch()`.

## Local Invariants & Gotchas
- **Two-Phase Batching + VRAM Handoff:** `retrieve_batch()` embeds and reranks all queries in Phase 1, then `pipeline.release_retrieval_vram()` invokes `.unload()` on lazy PyTorch models before Phase-2 LLM serving starts (frees ~1.6-4 GB on single-GPU hosts).
- **Multi-GPU Device Pinning:** Always use `f"cuda:{torch.cuda.current_device()}"` (never bare `"cuda"`) in `BGEM3TorchEmbedder` and `TorchCrossEncoderReranker`.
- **Language Check on Sparse Retrievers:** HaUI AI4Industry docs/questions are Vietnamese + EN technical codes. English-only ModernBERT sparse encoders (`SPARSEUP-v2`, 0/12 VI whole-token hits) must NEVER replace `IndustrialTokenizer + BM25s`. On GPU servers, use **`BAAI/bge-m3` native lexical sparse weights** (`100% R@1 / 1.0000 MRR` on 2,966 chunks, 0 training).
- **CRAG Calibration:** Keep `enable_relevance_filter=true`. Verified on 596-Q Marathon: `min_rerank_score=0.25` for `BGE-Reranker-v2-m3` keeps `24/24` In-KB (`100%` acc), lifts KB-overlapping CyberMetric questions by `+7.7%` (`86.2%` vs `78.5%`), and filters `86.7%-90.9%` of out-of-KB questions cleanly. Use `min_rerank_score=0.50` for `d1_systemone`.

## Verify
```bash
pytest tests/test_tokenizer_industrial.py tests/test_end_to_end.py -v
```
