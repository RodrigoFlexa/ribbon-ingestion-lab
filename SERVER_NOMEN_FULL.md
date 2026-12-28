# NOMEN Full — paired Qwen2.5-14B server ablation

This is a **new protocol**, not a resumption/relabeling of the old NOMEN or ORBIT campaigns. The default reference NOMEN uses zero generative calls during compilation and retrieval, plus exactly one Qwen final-reader call. The optional assisted arms each add one question-only compiler call before retrieval. No LLM ever certifies, selects or rewrites retrieved evidence in NOMEN. IRCoT-style controls intentionally use intermediate generation. No gold information crosses the evaluator boundary.

## Methods

| Method | Role | Initial / retrieval / final generative calls per completed QA |
|---|---|---|
| `rag_dense` | same E5 full-corpus search | 0 / 0 / 1 |
| `rag_hybrid_full` | global dense + BM25, reranked with the same CE, no cards | 0 / 0 / 1 |
| `ircot_dense` | iterative reasoning + dense search, same final reader | 0 / 1–4 / 1 |
| `ircot_hybrid` | iterative reasoning + hybrid CE search, same final reader | 0 / 1–4 / 1 |
| `nomen_flat` | earlier reference resolution without Full/Ribbon extensions | 0 / 0 / 1 |
| `ribbon_full_static` | Full candidate pool without slot reduction/beam | 0 / 0 / 1 |
| `nomen_full` | deterministic compilation, cards, hybrid candidate pool, literal CE + extractive pointer, soft types, beam, lookahead, bridge, competing derivations | 0 / 0 / 1 |
| `nomen_full_no_reduce` | same Full machinery, keep original descriptions instead of substituting bound surface | 0 / 0 / 1 |
| `nomen_full_no_ribbon` | removes card-based candidate retrieval, title card preference and card-linked bridge gating; retains shared gazetteer/NER | 0 / 0 / 1 |
| `nomen_full_no_lookahead` | Full minus independent continuation score | 0 / 0 / 1 |
| `nomen_full_no_bridge` | Full minus seed/closure bridges | 0 / 0 / 1 |
| `nomen_full_no_pointer` | Full minus extractive pointer augmentation; mention + CE retained | 0 / 0 / 1 |
| `nomen_full_llm_correct` | Qwen sees only question and deterministic syntactic draft; validated suggested repair or deterministic fallback | 1 / 0 / 1 |
| `nomen_full_llm_compile` | Qwen sees only question; validated proposed slot structure or deterministic fallback | 1 / 0 / 1 |

`no_ribbon` is an ablation of *card access*, not deletion of all memory-derived lexical identities. `nomen_flat` is a separate older baseline, not a single-component ablation. IRCoT is a budget-matched adaptation, not a claim of reproducing the original published IRCoT results. All methods read at most five unique passages; the reader sees the **original** question and passages only, never a plan, compiled slots, gold IDs, candidate scores or answer suggestions. The Qwen reader uses plain text, facts before answer, and asks for the best-supported short answer even under incomplete evidence. No forced reader JSON or repair generation. Compiler JSON is separately validated (dependencies, reachability, size, evidence-free vocabulary, anchors, numbers, negation); this does not prove semantic equivalence. Invalid/truncated compiler output triggers one deterministic fallback and remains visible in the logs.

## DL-28 setup (GPU 0 already runs vLLM)

Use a fresh checkout so the existing experiments and environment are untouched. Reuse the previous working virtual environment and exported memory. If the environment differs, substitute its location. This branch does not start, stop, or reconfigure vLLM.

```bash
cd ~
git clone --branch nomen-full-qwen-ablation --single-branch \
  https://github.com/RodrigoFlexa/ribbon-ingestion-lab.git ribbon-nomen-full-qwen
cd ~/ribbon-nomen-full-qwen
source ~/ribbon-ingestion-v4/.venv/bin/activate
python -m pip install -r requirements-nomen.txt
python -c 'import spacy; spacy.load("en_core_web_sm"); print("spaCy OK")' \
  || python -m spacy download en_core_web_sm
python -m unittest qa.test_nomen qa.test_nomen_full qa.test_nomen_server -v
curl -fsS http://127.0.0.1:8620/v1/models
```

Use the exact model ID returned by `/v1/models` (historically `qwen2.5:14b`) and the correct vLLM port. If the server requires an API key, export `VLLM_API_KEY` privately. The tokenizer must match the loaded checkpoint. The default E5 model is `intfloat/e5-base-v2`; the CE is the pinned `cross-encoder/ms-marco-MiniLM-L6-v2`; the Full pointer is `distilbert/distilbert-base-cased-distilled-squad`, a frozen extractive neural classifier, not a text generator. First run may download this pointer (or use `--pointer-model /path/to/local/checkpoint`). Pass `--offline-models --offline-tokenizer` only if those checkpoints are present locally. The run fails explicitly rather than silently dropping a requested model. CPU retrieval is the default and does not consume GPU 0. If another GPU is explicitly free/allocated, e.g. GPU 1, use `CUDA_VISIBLE_DEVICES=1` and `--retrieval-device cuda:0` with a **new** embedding asset directory; do not change the running vLLM process. Check `nvidia-smi` first.

## Fast smoke: 3 questions per benchmark, 9 unique questions, 81 QA records

```bash
export ORBIT_ROOT="$HOME/orbit-assets"
export E5_ASSETS="$HOME/ribbon-ingestion-v4/runs/v4_server_assets_e5"
export QWEN_MODEL='qwen2.5:14b'
mkdir -p runs/nomen_qwen_smoke
bash run_nomen_server.sh --out runs/nomen_qwen_smoke \
  --orbit-root "$ORBIT_ROOT" --asset-dir "$E5_ASSETS" \
  --url http://127.0.0.1:8620/v1 --model "$QWEN_MODEL" --n 3 \
  --methods rag_dense rag_hybrid_full ircot_dense ircot_hybrid nomen_flat \
    ribbon_full_static nomen_full nomen_full_llm_correct nomen_full_llm_compile \
  2>&1 | tee runs/nomen_qwen_smoke/console.log
```

The E5 assets are reused only if the existing manifest matches the encoder/checkpoint, Torch version, device type, corpus hash and array hash. If mismatched, use a new cache directory, e.g. `--asset-dir runs/nomen_e5_assets_cpu`; a cold cache must encode all passages and can be much slower. Do not delete prior assets. The default vLLM context is 8192, verify the endpoint capacity; adjust `--context` if necessary. Completed rows have exactly one final reading; no retry on malformed output. Transport interruption leaves an ambiguous in-flight call and may require an explicit rerun of the uncommitted record.

## Complete small ablation: 10 questions per benchmark, 30 unique, 420 QA records

```bash
mkdir -p runs/nomen_qwen_ablation10
bash run_nomen_server.sh --out runs/nomen_qwen_ablation10 \
  --orbit-root "$ORBIT_ROOT" --asset-dir "$E5_ASSETS" \
  --url http://127.0.0.1:8620/v1 --model "$QWEN_MODEL" --n 10 \
  2>&1 | tee runs/nomen_qwen_ablation10/console.log
```

Use `tmux new -s nomen-ablation` before running if persistent SSH sessions are needed. Reissue **the identical command** to resume after interruption; manifests reject changed code/models/data/settings. Output directories must differ between smoke and ablation. Compiler responses are journaled separately before retrieval, so an interrupted reader does not require another compiler completion for an already recorded question/arm. The macro summary averages the per-benchmark metrics; never compare incomplete arms without their paired sample sizes. The seed is a development seed (not an independent holdout; previous prompt/architecture experiments may overlap). Do not claim a statistically general improvement from 30 questions. Results from this E5/pointer configuration are not directly equivalent to the historical Nomic or Claude pilot.

## Inspect / bring results back

```bash
cat runs/nomen_qwen_ablation10/progress.json
cat runs/nomen_qwen_ablation10/summary.json
cat runs/nomen_qwen_ablation10/paired.json
tail -n 20 runs/nomen_qwen_ablation10/console.log
tar -czf nomen_qwen_ablation10-results.tar.gz -C runs nomen_qwen_ablation10
```

`summary.json` gives R@5, full support coverage, F1, EM, total tokens, three separate call counts, parse failures, facts-before-answer frequency, compiler acceptance/change rates, and costs. `paired.json` gives same-ID differences against RAG, IRCoT, flat NOMEN and Full. Each method JSONL stores original question, selected IDs, literal evidence witnesses, compiled program, raw reader output, compiler validation outcomes, and timing. Raw benchmark data/results and model weights are not part of the Git branch.

Local verification: discriminative E5/CE CLI fixture and unit tests (including both compiler modes, invalid program fallback, generation accounting, comparison and pointer offsets). The actual server Qwen and pointer checkpoint must still be tested in the smoke; no benchmark accuracy or latency claim is made before that run.
