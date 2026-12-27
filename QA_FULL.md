# Full-corpus QA: memory × retrieval

This is a separate second-stage experiment. **Do not pull or change code while
the intrinsic campaign is running; wait until it finishes.** The existing root
ingestion modules and entrypoints remain unchanged. This stage lives in `qa/`.

## Why a new full memory is needed

The pilot's 306 MuSiQue and 155 2Wiki episodes are *support-enriched* diagnostic
subsets. They are not complete memories. Evaluating all questions on them would
confound missing corpus evidence with retrieval failure. The exported ORBIT
corpora verified on the desktop have 11,656 MuSiQue passages and 6,119 2Wiki
passages, and **1,000 questions each**. The new reader runs on every question
in each supplied *_q.json (no implicit sampling); this does not claim to cover
other editions or all questions in the upstream benchmark releases.

Full ingestion processes **all source episodes in natural file order**, without
reading any question, answer, supporting passage ID or bridge label. The earlier
pilot's SQLite completion cache can be imported after the pilot has finished:
only exact prompt/model keys hit. We do **not** copy the pilot's hard disks or
support-selected prefix into the full corpus because this would propagate
its different title gazetteer and gold-enriched ingestion order.

Model-independent local annotation is parallelized across passages; resolution
against the evolving registry is chronological in each memory arm, and arms
are independent. Identical annotation regimes are shared. Legacy uses the
original frozen builder and keeps its liberal aliases; other methods preserve
opaque disk IDs, literal provenance, unresolved references and scoped values.

## 1. Install (after the pilot finishes)

```bash
cd ~/ribbon-ingestion-lab
git pull --ff-only origin main
source .venv/bin/activate
python -m pip install -r requirements-qa.txt
python -m unittest qa.test_qa -v
curl -fsS http://127.0.0.1:8620/v1/models
export ORBIT_ROOT="$HOME/orbit-assets"
ls -lh "$ORBIT_ROOT/data/"{musique,2wikimultihopqa}_{q,corpus}.json
```

The default encoder is `intfloat/e5-base-v2` using the Transformers tokenizer
and masked mean/L2 pooling, query/passage prefixes, one shared embedding space
for all search methods and tau windows. It downloads the weights if absent;
you can prefetch or specify a local snapshot with `--embed-model /path/to/model
--offline-encoder`. Use an E5-compatible checkpoint because the implementation
uses E5 prefixes and pooling. Text is capped at 512 encoder tokens, consistently
for every method. This is a deliberate replacement for the previous
Ollama/Nomic encoder, because the given vLLM endpoint serves only chat.
Consequently historical scores with Nomic are **not exact numeric reproduction**.
All methods in the new matrix are evaluated in the same E5 space. If the model
download is blocked, obtain the E5 snapshot via an authorized server environment
or point at an already available matching snapshot; never mix Nomic document
vectors with E5 queries.

The Qwen chat endpoint remains loopback port 8620, exact model
`qwen2.5:14b`, 8192 context. No extra Ollama/vLLM process is started.
The encoder runs on CPU unless explicitly selected. For GPU embedding, choose
a **free GPU other than the Qwen GPU** and use `CUDA_VISIBLE_DEVICES=1` and
`--embed-device cuda:0` (relative index). Confirm the GPU availability with
`nvidia-smi` first. The QA client cannot move the already running vLLM model.
If PyTorch cannot see the requested CUDA device, the run fails rather than
quietly switching to CPU.

## 2. Build the full memories

Suggested default matrix: legacy, anchored_referential, anchored_adaptive and
llm_open_relevant. Review the pilot results first; replace the new methods
with the winning alternatives if desired. All 14 ingestion arms are accepted.
Selection based on benchmark pilot scores is exploratory. The full-cohort
report also provides pilot and outside-reference-pilot strata; this does not
turn the latter into a new independent benchmark.

```bash
tmux new -s ribbon-full
bash run_full_memory.sh \
  --data-root "$ORBIT_ROOT" \
  --out runs/full_memory_qwen14b \
  --datasets musique 2wikimultihopqa \
  --memories legacy anchored_referential anchored_adaptive llm_open_relevant \
  --annotation-workers 24 \
  --workers 4
```

Optional: add e.g. `--cache-from runs/musique_reference_qwen14b
runs/2wiki_reference_qwen14b` **if both pilot directories exist and have finished**.
The cache is copied, not modified in-place. A full run is much more expensive
than the pilot, especially for LLM-based linking (tens of thousands of passages
and a variable number of decisions). Completed journals resume automatically.
Do not run two processes against the same output directory. The full ingestion
config records exact raw corpus hashes, method names and completion signatures.

Progress:

```bash
watch -n 30 'python -m qa.status --memory-root runs/full_memory_qwen14b'
```

## 3. Real-model smoke test after sealed full ingestion

```bash
CUDA_VISIBLE_DEVICES=1 bash run_qa.sh \
  --data-root "$ORBIT_ROOT" \
  --memory-root runs/full_memory_qwen14b \
  --out runs/qa_smoke_qwen14b \
  --datasets musique 2wikimultihopqa \
  --embed-device cuda:0 \
  --embedding-cache runs/qa_shared_embeddings.sqlite \
  --workers 4 --n 3
```

Use CPU if GPU 1 is occupied: remove CUDA_VISIBLE_DEVICES and use
`--embed-device cpu`. This smoke intentionally limits only QA questions,
not the full memory. It verifies the actual endpoint and encoder. It is not the
reported benchmark. If you switch device/model, use a new embedding cache or
allow the device-specific cache keys; do not resume an old QA out with a changed
configuration.

## 4. All questions, default 30 configurations per dataset

The seven ORBIT family variants are crossed with four memories, plus the two
mandatory baselines. That's **30 configurations x 2,000 questions = 60,000 QA
records** for the current exported cohorts. It includes non-generative PlanOnly,
and a separate PlanReader that keeps the same selected evidence and uses Qwen
to answer. Baselines run once per dataset, not once per memory.

```bash
CUDA_VISIBLE_DEVICES=1 bash run_qa.sh \
  --data-root "$ORBIT_ROOT" \
  --memory-root runs/full_memory_qwen14b \
  --out runs/qa_full_qwen14b \
  --datasets musique 2wikimultihopqa \
  --embed-device cuda:0 \
  --embedding-cache runs/qa_shared_embeddings.sqlite \
  --workers 12
```

**Do not pass --n in the full campaign.** The runner gets every question ID
from the original corpus export and rejects incomplete/mismatched full memories.
You may run only MuSiQue first with `--datasets musique`; use a separate out
for 2Wiki if so. Repeat the identical command to resume a stopped campaign.
Changing worker count is safe if the other settings are unchanged.

| Search | Mechanism |
|---|---|
| orbit_original | Previous folded ORBIT, eight allocated verification calls |
| orbit_b0 | Same folded ORBIT without certification |
| tau_lexical | ORBIT-Next witness search with lexical relation proximity |
| tau_vector | ORBIT-Next shortlisted local evidence windows scored by vector similarity |
| orbit_meet | ORBIT-Next two-pass forward/suffix-message search |
| orbit_planonly | Frozen folded search + grounded non-generative span and witness reranking (one logical planning call) |
| orbit_planreader | PlanOnly's identical retrieval order + one Qwen reader call |
| rag_dense | Dense RAG, no structured memory |
| ircot_dense | Existing controlled dense IRCoT adaptation, no structured memory |

Additional flags: `--methods orbit_original orbit_b0 tau_lexical tau_vector
orbit_meet orbit_planonly orbit_planreader orbit_witness orbit_sigma orbit_refine
orbit_b2` to include the other frozen variants. Default folded, PlanOnly and
baseline context limit is 5 passages; witness variants use 7 as in ORBIT-Next.
Optionally specify `--context-k 10` for a common context cap. The exact shared
reader packs complete passages within the Qwen context and records the actual
passage IDs read; if tail passages must be removed, recall is measured both
before and after packing. The verifier budget is not a reader budget.

Default `--identity-mode lexical` preserves the old query-time string rescue
as well as the hard disk. This can *mask* differences in memory identity.
As a second, separate study, run the same matrix with
`--identity-mode hard --out runs/qa_full_qwen14b_hard`. For known disk IDs the
hard setting only traverses committed disk membership; exact lexical aliases
still allow query constants to identify multiple candidate disks. Unbound
certified strings still use string lookup if needed; no provisional candidate
edge is promoted to a hard union. Lexical and hard protocols apply equally
to each memory, including legacy. The two reports must not be mixed.

## 5. Monitor and interpret

```bash
python -m qa.report --out runs/qa_full_qwen14b
watch -n 30 'python -m qa.report --out runs/qa_full_qwen14b'
cat runs/qa_full_qwen14b/comparison.txt
```

Per question records contain answer and alias-max F1/EM, retrieved/actually-read
passages, R@5/R@10 prefixes (R@10 equals the shorter context's recall if fewer
than ten passages are selected), complete support, pre-reader pool recall,
plan, trace/witnesses, logical calls/tokens, physical calls and embedding
usage. Plans are generated once and shared; logical planning cost is added
to all structural runs but physical planning is reported once. PlanOnly never
invokes a final LLM; its LLM call count consists solely of decomposition.
PlanReader's deterministic search results are cached within the question.
The report only scores complete arms and provides paired bootstrap CIs against
RAG/IRCoT and the corresponding legacy-memory variant, and interaction
contrasts against b0. This isolates representation and retrieval effects,
without claiming identical computational expenditure for every algorithm.

Offline tests cover all the supported search variants, memory mapping, homonym
separation, missing-memory rejection, resume and paired reporting with
synthetic data and a mock LLM/encoder. The actual DL-28 Qwen and GPU encoder
must still be verified via the real smoke test. No real QA F1 is claimed before
running it. The full-corpus builder does not reconstruct missing datasets.
