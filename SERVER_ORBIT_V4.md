# ORBIT V4 — DL-28 / vLLM

Independent server campaign with Qwen2.5 14B, E5 embeddings and the pretrained
MS MARCO MiniLM-L6 cross-encoder. Existing Ollama runs and earlier full-memory
ingestion/QA campaigns are not modified. No new vLLM or Ollama service is
launched. All six methods use the same model, reader, encoder, full corpus and
five-passage retrieval limit. The server uses E5 for both queries and corpus;
NEVER use Nomic document vectors with E5 queries. This is not a controlled
LLM-size-only comparison with the desktop (encoder/backend also differ).

Methods: `rag_dense`, `orbit_b0`, `orbit_original`, `folded_multi`,
`hybrid_neural`, `orbit_neural`. Default cohort: all 1,000 exported questions
per dataset (MuSiQue, 2WikiMultiHopQA, HotpotQA) and 27,586 source passages,
18,000 paired QA evaluations. All source text and raw ribbon memories must
be aligned and complete. Gold labels are only used after prediction.

## 1. Checkout without disturbing another running job

On the Linux server (assuming the existing clone is `~/ribbon-ingestion-lab`):

```bash
cd ~/ribbon-ingestion-lab
git fetch origin orbit-v4-vllm
git worktree add -b orbit-v4-vllm ~/ribbon-ingestion-v4 origin/orbit-v4-vllm
cd ~/ribbon-ingestion-v4
```

If the worktree already exists, `cd ~/ribbon-ingestion-v4` instead. Do not
pull/update a worktree while its campaign is active. Use a fresh environment
or the server's existing compatible environment **only when safe to install
packages into it**. Fresh environment example:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-v4.txt
python -m unittest qa.test_campaign_server_v4 qa.test_orbit_local_v4 -v
curl -fsS http://127.0.0.1:8620/v1/models
nvidia-smi
```

If the existing venv already has CUDA-compatible PyTorch, it can be reused
after other runs finish; avoid altering a shared live environment. Verify
the returned model ID is `qwen2.5:14b`. If the server is offline, use local
cached checkpoints or the exact local model/tokenizer directories via
`--tokenizer`, `--embed-model`, `--reranker-model` and the corresponding
`--offline-tokenizer --offline-encoder --offline-reranker` flags. The
cross-encoder revision is pinned for the Hub model. When changing checkpoint,
encoder, code or retrieval settings, use a new output/asset directory.

## 2. Assets (not distributed via Git)

```bash
export ORBIT_ROOT="$HOME/orbit-assets"
mkdir -p "$ORBIT_ROOT/data" "$ORBIT_ROOT/mem"
for ds in musique 2wikimultihopqa hotpotqa; do
  ls -lh "$ORBIT_ROOT/data/${ds}_q.json" \
         "$ORBIT_ROOT/data/${ds}_corpus.json" \
         "$ORBIT_ROOT/mem/${ds}_memory.json.gz"
done
```

If missing, run from the desktop PowerShell using the configured SSH alias;
these are exactly the aligned original memory files, NOT the Nomic vectors.
Check for existing server files first and copy only if needed/known identical.

```powershell
$root = "$env:USERPROFILE\OneDrive\Documentos\GitHub\AIIMS\papers\RibbonRAG\ORBIT"
ssh dl-28 'mkdir -p ~/orbit-assets/data ~/orbit-assets/mem'
foreach ($ds in 'musique','2wikimultihopqa','hotpotqa') {
  scp "$root\data\${ds}_q.json" "$root\data\${ds}_corpus.json" dl-28:~/orbit-assets/data/
  scp "$root\mem\${ds}_memory.json.gz" dl-28:~/orbit-assets/mem/
}
```

The runner checks passage IDs, raw memory text/order, vector dimensions,
normalization, hashes and exact default export counts. It never publishes
assets or results. Corpus vectors are created in `runs/v4_server_assets_e5`
with a persistent cache; no re-encoding on compatible resume. If possible,
build corpus embeddings on an independently verified **free GPU**; otherwise
CPU is safe (but preparation can be slow). To use a separate physical GPU 1,
for example, prefix a command with `CUDA_VISIBLE_DEVICES=1` and add
`--embed-device cuda:0`. Do not pick GPU 1 without checking `nvidia-smi`.
Keep the same device/encoder flags on resume; reranker defaults to CPU.

## 3. Doctor and resumable 50-question prefix

```bash
cd ~/ribbon-ingestion-v4
source .venv/bin/activate
export ORBIT_ROOT="$HOME/orbit-assets"
bash run_v4_server.sh \
  --out runs/v4_server_doctor --orbit-root "$ORBIT_ROOT" --doctor
```

The doctor loads the real encoder/reranker, probes the existing Qwen API,
validates source file counts and performs a tiny embedding/reranking check.
It makes no benchmark claims. The first real run builds the full E5 index
and validates raw memory alignment. Start a persistent terminal:

```bash
tmux new -s orbit-v4-server
cd ~/ribbon-ingestion-v4
source .venv/bin/activate
export ORBIT_ROOT="$HOME/orbit-assets"
mkdir -p runs/v4_server_qwen14b
set -o pipefail
bash run_v4_server.sh --out runs/v4_server_qwen14b \
  --orbit-root "$ORBIT_ROOT" --workers 4 --block 8 --stop-after 50 \
  2>&1 | tee -a runs/v4_server_qwen14b/campaign.log
```

After 50 questions per dataset (900 QA records), the phase becomes `paused`,
not `complete`. Every committed result and plan is retained. The full cohort
is fixed from the beginning: `--stop-after` is only a scheduling limit, not a
new benchmark sample. Worker count/block are also scheduling controls.

Resume the same run with no `--stop-after`. After checking load, start with
4 workers, then consider 8; vLLM can queue/batch concurrent requests without
starting a new server. Do not overcommit a shared GPU. There is no promise of
a numerical speedup until measured. `--workers`/`--block` can change on resume;
model, code, corpus, encoder and retrieval settings cannot.

```bash
bash run_v4_server.sh --out runs/v4_server_qwen14b \
  --orbit-root "$ORBIT_ROOT" --workers 8 --block 8 \
  2>&1 | tee -a runs/v4_server_qwen14b/campaign.log
```

Detach with Ctrl+B, then D. Reattach with `tmux attach -t orbit-v4-server`.
Do not start two processes with the same `--out` directory. The runner
commits each method under a journal lock, retries transient HTTP errors in
the existing vLLM client, and resumes only missing records after failure.

## 4. Monitor

```bash
cd ~/ribbon-ingestion-v4
source .venv/bin/activate
python -m qa.campaign_server_v4 --out runs/v4_server_qwen14b --status
tail -n 30 -f runs/v4_server_qwen14b/campaign.log
```

`progress.json`, `comparison.txt`, per-dataset `summary.json`, `paired.json`,
and the method JSONL files retain metrics, evidence, plans, cost and timing.
`complete.json` is written only after all 18,000 records exist. For a
separate local-observed subgroup, optionally supply the V4 desktop campaign
config as `--observed-config` at first invocation; IDs are frozen in the
manifest. Without it, no independent-holdout claim is made.
