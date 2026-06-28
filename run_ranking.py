import json
import os
import csv
import time
import torch
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import islice
from ranker import model  # Your sentence-transformer model

# ── Config ────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, "candidates.jsonl")
TOP_N        = 100

# Scoring constants
DOMAIN_PENALTY_VALUE    = 0.5
DOMAIN_PENALTY_KEYWORDS = {"tcs", "accenture", "wipro"}   # lower-case

JD_TEXT = (
    "Large Language Models LLMs Natural Language Processing NLP "
    "semantic search embeddings vector databases evaluation frameworks"
)

# I/O parallelism
IO_WORKERS = min(8, (os.cpu_count() or 4))

# Auto-tune batch size based on available VRAM
def _auto_batch_size() -> int:
    if not torch.cuda.is_available():
        return 256          # CPU: small batches to keep RAM usage flat
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if vram_gb >= 16:
        return 2048
    if vram_gb >= 8:
        return 1024
    return 512              # ≥4 GB (e.g. RTX 3050 6 GB)

BATCH_SIZE = _auto_batch_size()
# ──────────────────────────────────────────────────────────────────────────────


# ── Text helpers ──────────────────────────────────────────────────────────────

def build_candidate_text(candidate: dict) -> str:
    history_parts = [
        f"{j.get('title', '')} {j.get('description', '')}"
        for j in candidate.get("career_history", [])
    ]
    return (
        f"{candidate.get('headline', '')} "
        f"{candidate.get('summary', '')} "
        + " ".join(history_parts)
    )


# ── Vectorised feature extraction ─────────────────────────────────────────────

def extract_features_batch(candidates: list[dict], texts: list[str]):
    """
    Returns three 1-D float32 numpy arrays (length = len(candidates)):
        penalties    – 0.5 if domain-penalised, else 1.0
        multipliers  – engagement multiplier ≥ 1.0
        notice_days  – for the reasoning string only
    """
    n          = len(candidates)
    penalties  = np.ones(n, dtype=np.float32)
    mults      = np.ones(n, dtype=np.float32)
    notices    = np.empty(n, dtype=np.int32)

    for i, (c, t) in enumerate(zip(candidates, texts)):
        # ── domain penalty ────────────────────────────────────────────────
        tl = t.lower()
        if any(kw in tl for kw in DOMAIN_PENALTY_KEYWORDS):
            box = DOMAIN_PENALTY_VALUE
            penalties[i] = box

        # ── engagement multiplier ─────────────────────────────────────────
        sig  = c.get("redrob_signals", {})
        mult = 1.0
        if sig.get("open_to_work_flag", False):
            mult += 0.15
        if sig.get("recruiter_response_rate", 0.0) > 0.8:
            mult += 0.10
        notice = c.get("notice_period_days", 90)
        if notice <= 30:
            mult += 0.05
        mults[i]   = mult
        notices[i] = notice

    return penalties, mults, notices


# ── Parallel JSONL loader ─────────────────────────────────────────────────────

def _parse_chunk(lines: list[str]) -> tuple[list[dict], list[str]]:
    """Parse a list of raw JSONL lines; skip malformed ones."""
    cands, texts = [], []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            c = json.loads(line)
            cands.append(c)
            texts.append(build_candidate_text(c))
        except json.JSONDecodeError:
            pass
    return cands, texts


def load_candidates_parallel(path: str, workers: int = IO_WORKERS):
    """Read JSONL in parallel chunks → (candidates, texts)."""
    with open(path, "r", encoding="utf-8") as fh:
        all_lines = fh.readlines()          # single I/O pass; ~100 k × ~1 KB ≈ 100 MB

    chunk_size = max(1, len(all_lines) // workers)
    chunks     = [all_lines[i: i + chunk_size] for i in range(0, len(all_lines), chunk_size)]

    all_cands, all_texts = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_parse_chunk, ch): ch for ch in chunks}
        for fut in as_completed(futures):
            cands, texts = fut.result()
            all_cands.extend(cands)
            all_texts.extend(texts)

    return all_cands, all_texts


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    participant_id = input("Enter your registered Team/Participant ID: ").strip()
    if not participant_id:
        print("❌  Participant ID cannot be empty.")
        return

    output_path = os.path.join(SCRIPT_DIR, f"{participant_id}.csv")
    t_start     = time.perf_counter()

    # ── Device setup ──────────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = device == "cuda"          # FP16 only on GPU
    print(f"\n🖥️  Device: {device.upper()}")
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"    GPU  : {props.name}")
        print(f"    VRAM : {props.total_memory / 1e9:.1f} GB")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark        = True   # auto-tune CUDNN kernels

    print(f"    Batch: {BATCH_SIZE}  |  FP16: {use_fp16}  |  IO workers: {IO_WORKERS}")

    # ── Step 1 · Load ─────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    print("\n📂  Loading candidates (parallel) …")
    candidates, texts = load_candidates_parallel(DATASET_PATH)
    print(f"✅  Loaded {len(candidates):,} candidates in {time.perf_counter()-t0:.2f}s")

    # ── Step 2 · Pre-compute features (vectorised, on CPU) ────────────────────
    t0 = time.perf_counter()
    print("\n🔢  Extracting features …")
    penalties_np, mults_np, notices_np = extract_features_batch(candidates, texts)
    print(f"✅  Features done in {time.perf_counter()-t0:.2f}s")

    # ── Step 3 · Embed all candidates ─────────────────────────────────────────
    t0 = time.perf_counter()
    print(f"⚡  Embedding {len(texts):,} candidates …")
    encode_kwargs = dict(
        batch_size          = BATCH_SIZE,
        show_progress_bar   = True,
        convert_to_tensor   = True,
        device              = device,
        normalize_embeddings= True,
    )
    # FP16 cuts VRAM ~50 % and is ≈2× faster on Ampere+ GPUs
    if use_fp16:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            cand_embeddings = model.encode(texts, **encode_kwargs)
    else:
        cand_embeddings = model.encode(texts, **encode_kwargs)

    print(f"✅  Embeddings done in {time.perf_counter()-t0:.2f}s  "
          f"shape={tuple(cand_embeddings.shape)}")

    # ── Step 4 · JD vector + cosine scores ───────────────────────────────────
    print("\n🎯  Encoding job description …")
    jd_vector = model.encode(
        JD_TEXT,
        convert_to_tensor   = True,
        device              = device,
        normalize_embeddings= True,
    )
    if use_fp16:
        jd_vector = jd_vector.half()

    # Batched matmul on GPU → shape (N,); same as cosine because L2-normed
    cos_scores = torch.matmul(cand_embeddings.float(), jd_vector.float())  # FP32 result

    # ── Step 5 · Vectorised scoring ───────────────────────────────────────────
    t0 = time.perf_counter()
    print("\n🏆  Scoring (vectorised) …")
    penalties_t  = torch.from_numpy(penalties_np).to(device)
    mults_t      = torch.from_numpy(mults_np).to(device)
    final_scores = (cos_scores * penalties_t * mults_t).cpu()   # shape (N,)

    # ── Step 6 · Strict Multi-Key Sorting with Tie-Breaker Rule ───────────────
    scores_np = final_scores.numpy()
    
    # Bundle index, final score, and candidate_id for stable CPU sorting
    sort_pool = []
    for idx, score in enumerate(scores_np):
        c_id = candidates[idx].get("candidate_id", f"CAND_{idx:07d}")
        sort_pool.append((idx, float(score), c_id))
        
    # Sort Rule: 1. Score descending (-x[1]), 2. Candidate ID ascending (x[2])
    sort_pool.sort(key=lambda x: (-x[1], x[2]))
    
    k = min(TOP_N, len(sort_pool))
    top_k = sort_pool[:k]
    print(f"✅  Scored + sorted with tie-breakers in {time.perf_counter()-t0:.4f}s")

    # ── Step 7 · Write CSV ────────────────────────────────────────────────────
    print(f"💾  Writing {k} rows → {output_path}")
    cos_cpu = cos_scores.cpu().numpy()

    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["candidate_id", "rank", "score", "reasoning"]
        )
        writer.writeheader()
        for rank, (idx, score, c_id) in enumerate(top_k, start=1):
            writer.writerow({
                "candidate_id": c_id,
                "rank"        : rank,
                "score"       : round(score, 6),
                "reasoning"   : (
                    f"Semantic: {cos_cpu[idx]*100:.1f}% | "
                    f"Penalty: {penalties_np[idx]} | "
                    f"Multiplier: {mults_np[idx]:.2f} | "
                    f"Notice: {notices_np[idx]}d"
                ),
            })

    elapsed = time.perf_counter() - t_start
    print(f"\n🎉  Done in {elapsed:.1f}s  →  {output_path}")
    print(f"    Validate: python validate_submission.py {participant_id}.csv")


if __name__ == "__main__":
    main()