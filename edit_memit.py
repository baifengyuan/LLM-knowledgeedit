
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import json
import os
import time
import gc
import random
import numpy as np
from tqdm import tqdm

# ============================================================
# 1. 基础配置
# ============================================================
MODEL_NAME = "Qwen/Qwen2.5-0.5B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EDIT_LAYERS = [12, 13, 14]
NUM_EDIT = 50
NUM_LOCALITY = 50
LAMBDA_REG = 100.0
V_STAR_STEPS = 5
V_STAR_LR = 1.0
MAX_NEW_TOKENS = 10


OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_PATH = os.path.join(OUTPUT_DIR, "memit_results.json")
CHECKPOINT_PATH = os.path.join(OUTPUT_DIR, "memit_checkpoint.pt")

# ============================================================
# 2. 重述模板映射（用于泛化 PS 指标）
# ============================================================
REPHRASE_TEMPLATES = {

}

# Relation-ID → rephrase template (subject-first, answer-last)
RELATION_REPHRASES = {
    "P103": "The native language of {subject} is",
    "P140": "{subject} practices the religion of",
    "P17":  "The country where {subject} is located is",
    "P190": "The twin settlement of {subject} is",
    "P106": "The occupation of {subject} is being a",
    "P127": "The company that owns {subject} is",
    "P413": "The typical position that {subject} plays is",
    "P136": "The genre of music that {subject} performs is",
    "P641": "The sport that {subject} participates in is",
    "P39":  "The official position held by {subject} is",
    "P264": "The record label that {subject} is signed to is",
    "P276": "The headquarters of {subject} is in",
    "P47":  "The country that shares a border with {subject} is",
    "P361": "A notable part of {subject} is",
    "P36":  "The capital city governing {subject} is",
    "P159": "The place where {subject} is headquartered is",
    "P19":  "{subject} was born in the country of",
    "P20":  "The place where {subject} died was in",
    "P27":  "The country of citizenship of {subject} is",
    "P30":  "The continent where {subject} is situated is",
    "P31":  "An instance or example of {subject} is",
    "P69":  "The educational institution {subject} attended was",
    "P101": "The field of work {subject} is involved in is",
    "P108": "The employer of {subject} is",
    "P112": "The person who founded {subject} is",
    "P118": "The league that {subject} competes in is",
    "P130": "The central bank that manages {subject}'s currency is",
    "P131": "The country located in the administrative territory of {subject} is",
    "P136": "The genre associated with {subject} is",
    "P137": "The subsidiary or operating division of {subject} is",
    "P141": "The IUCN conservation status of {subject} is",
    "P150": "The country that contains the administrative territory of {subject} is",
    "P155": "The follower or product that {subject} precedes is",
    "P156": "The predecessor that {subject} follows is",
    "P176": "The manufacturer that produces {subject} is",
    "P178": "The developer of {subject} is",
    "P200": "The lake where {subject} empties is",
    "P206": "The body of water that borders {subject} is",
    "P210": "The party that {subject} is a member of is",
    "P407": "The language in which {subject} is written is",
    "P449": "The original network that broadcasts {subject} is",
    "P463": "The member of the organization that includes {subject} is",
    "P488": "The chairperson that leads {subject} is",
    "P495": "The country where {subject} was created is",
    "P530": "The diplomatic relationship that {subject} maintains is with",
    "P740": "The location where {subject} was founded is",
    "P800": "The notable work that {subject} created is",
    "P937": "The city where {subject} works is",
    "P1365": "The replacement for {subject} is",
    "P1412": "The languages that {subject} speaks are",
    "P3373": "The sibling person of {subject} is",
    "P3640": "The former name or older form of {subject} is",
}


def generate_rephrase(prompt, subject, relation_id):
    """生成一个用于泛化测试的改写提示。"""
    clean_subject = subject.strip()

    if relation_id in RELATION_REPHRASES:
        return RELATION_REPHRASES[relation_id].format(subject=clean_subject)

    # Fallback: reorder the prompt
    prompt_clean = prompt.strip()
    if prompt_clean.endswith("is"):
        base = prompt_clean[:-2].strip()
        return f"What is the {base.lower()} of {clean_subject}? It is"
    elif prompt_clean.endswith("a"):
        return f"In which category does {clean_subject} belong? {clean_subject} is a"
    else:
        return f"What is the correct answer? {prompt_clean}"


# ============================================================
# 3. 数据准备
# ============================================================
def prepare_datasets(num_edit=NUM_EDIT, num_locality=NUM_LOCALITY):
    """加载 CounterFact 并将其拆分为 edit set, paraphrase set, and locality set."""
    print("=" * 60)
    print("Loading CounterFact dataset...")
    ds = load_dataset("NeelNanda/counterfact-tracing", split="train")

    # Shuffle deterministically
    indices = list(range(len(ds)))
    rng = random.Random(42)
    rng.shuffle(indices)

    # 分割: edit set (0:500), locality set (500:1000)
    edit_indices = indices[:num_edit]
    locality_indices = indices[num_edit:num_edit + num_locality]

    def build_requests(indices_list):
        requests = []
        for idx in indices_list:
            sample = ds[int(idx)]
            prompt = sample["prompt"].strip()
            subject = sample["subject"].strip()
            target_true = sample["target_true"].strip()
            target_false = sample["target_false"].strip()
            relation_id = sample.get("relation_id", "")

            rephrase = generate_rephrase(prompt, subject, relation_id)

            requests.append({
                "prompt": prompt,
                "subject": subject,
                "target_true": target_true,
                "target_new": target_false,   # edit to the "false" target
                "rephrase_prompt": rephrase,
                "relation_id": relation_id,
            })
        return requests

    edit_requests = build_requests(edit_indices)

    # 从不同样本构建本地请求
    locality_requests = []
    for idx in locality_indices:
        sample = ds[int(idx)]
        prompt = sample["prompt"].strip()
        target_true = sample["target_true"].strip()
        locality_requests.append({
            "prompt": prompt,
            "target_true": target_true,
        })

    print(f"  Edit set:      {len(edit_requests)} samples")
    print(f"  Locality set:  {len(locality_requests)} samples")
    return edit_requests, locality_requests


# ============================================================
# 4. 功能函数
# ============================================================
def find_subject_last_idx(prompt, subject, tok):
    """使用偏移映射定位提示中主题的最后一个标记索引。"""
    start_char = prompt.find(subject)
    if start_char == -1:
        # Try case-insensitive
        prompt_lower = prompt.lower()
        subject_lower = subject.lower()
        start_char = prompt_lower.find(subject_lower)
        if start_char == -1:
            raise ValueError(f"Cannot find subject '{subject}' in prompt '{prompt}'")

    encoded = tok(prompt, return_offsets_mapping=True, add_special_tokens=False)
    offsets = encoded["offset_mapping"]

    end_char = start_char + len(subject) - 1
    for i, (tok_start, tok_end) in enumerate(offsets):
        if tok_start is None or tok_end is None:
            continue
        if tok_start <= end_char < tok_end:
            return i

    raise ValueError(
        f"Cannot locate subject '{subject}' via offset mapping "
        f"(start={start_char}, end={end_char})"
    )


def generate_text(model, tokenizer, prompt, max_new=MAX_NEW_TOKENS):
    """为给定的提示生成文本续写。"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0, inputs.input_ids.shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def check_answer(generated, target):
    """检查目标答案是否出现在生成的文本中。"""
    return target.strip().lower() in generated.lower()


# ============================================================
# 5. MEMIT 核心算法
# ============================================================
def compute_k_and_vstar(model, tokenizer, request, layer_idx):
    """
    在给定层为单个请求提取关键 k 并优化 v*。将两个操作合并为单个初始前向传递以提高效率。
    """
    mlp = model.model.layers[layer_idx].mlp
    prompt = request["prompt"]
    subject = request["subject"]
    target_new = request["target_new"]


    mlp_data = {}

    def capture_hook(module, inp, out):
        mlp_data["input"] = inp[0].detach()
        mlp_data["output"] = out.detach()

    handle = mlp.register_forward_hook(capture_hook)
    encoded_prompt = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        model(**encoded_prompt)
    handle.remove()

    subj_idx = find_subject_last_idx(prompt, subject, tokenizer)
    h = mlp_data["input"][0, subj_idx]                    # [hidden_dim]
    v_orig = mlp_data["output"][0, subj_idx].clone()      # [hidden_dim]

    # SwiGLU key: k = SiLU(gate_proj(h)) * up_proj(h)
    k = (F.silu(mlp.gate_proj(h)) * mlp.up_proj(h)).detach().clone()

    # --- Optimize v* with gradient descent ---
    v = nn.Parameter(v_orig.clone())
    target_str = " " + target_new.strip()
    encoded_full = tokenizer(prompt + target_str, return_tensors="pt").to(model.device)
    prompt_len = encoded_prompt.input_ids.shape[1]
    target_labels = encoded_full.input_ids[0, prompt_len:]

    optimizer = torch.optim.Adam([v], lr=V_STAR_LR)

    def intervention_hook(module, inp, out):
        mask = torch.zeros_like(out)
        mask[0, subj_idx, :] = 1.0
        return out * (1 - mask) + v.unsqueeze(0) * mask

    handle_int = mlp.register_forward_hook(intervention_hook)
    best_loss = float("inf")
    best_v = v_orig.clone()

    try:
        for step in range(V_STAR_STEPS):
            optimizer.zero_grad()
            out = model(**encoded_full)
            pred_logits = out.logits[0, prompt_len - 1: -1, :]
            loss = F.cross_entropy(pred_logits, target_labels)

            if torch.isnan(loss) or torch.isinf(loss):
                break

            loss.backward()
            optimizer.step()

            with torch.no_grad():
                loss_val = loss.item()
                if loss_val < best_loss:
                    best_loss = loss_val
                    best_v = v.detach().clone()
    finally:
        handle_int.remove()

    return k, best_v.detach().clone(), subj_idx


def apply_memit_edit(model, tokenizer, requests, edit_layers, lambda_reg=LAMBDA_REG):
    """
    在多个层中应用 MEMIT 批量编辑。
    持检查点恢复：跳过已在检查点中保存的层。

    对于每一层：
    1. 为所有请求计算 k_i 和 v*_i
    2. 求解：W_new = argmin ||W·K - V*||²   λ||W - W_orig||²
    3. 更新 W_down
    """
    print("\n" + "=" * 60)
    print("MEMIT Batch Editing")
    print("=" * 60)

    total_requests = len(requests)

    # Resume from checkpoint if available
    completed_layers = set()
    if os.path.exists(CHECKPOINT_PATH):
        ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu")
        completed_layers = set(ckpt.get("completed_layers", []))
        print(f"  Resuming: layers already completed: {sorted(completed_layers)}")

    layers_updated = len(completed_layers)

    for layer_idx in edit_layers:
        if layer_idx in completed_layers:
            print(f"\n  Skipping layer {layer_idx} (already completed).")
            continue

        mlp = model.model.layers[layer_idx].mlp
        layer_start_time = time.time()

        print(f"\n--- Layer {layer_idx} / {model.config.num_hidden_layers} ---")
        print(f"  Extracting keys + optimizing v* for {total_requests} requests...")

        K_list = []
        V_star_list = []
        success_count = 0

        for i, request in enumerate(tqdm(requests, desc=f"  Layer {layer_idx}")):
            try:
                k, v_star, _ = compute_k_and_vstar(model, tokenizer, request, layer_idx)
                K_list.append(k.cpu())
                V_star_list.append(v_star.cpu())
                success_count += 1
            except Exception as e:
                print(f"    ⚠ Skipping request {i}: {e}")
                continue

        print(f"  Collected {success_count}/{total_requests} valid (k, v*) pairs.")

        if len(K_list) == 0:
            print(f"  No valid samples for layer {layer_idx}, skipping.")
            continue

        # ---- 批量最小二乘更新 ----
        print(f"  Computing batch least-squares update...")
        K = torch.stack(K_list).to(DEVICE)
        V_star = torch.stack(V_star_list).to(DEVICE)

        N = K.shape[0]
        W_down = mlp.down_proj.weight.data

        C = K @ K.T
        C.diagonal().add_(lambda_reg)

        delta = V_star.T - W_down @ K.T
        K_inv = torch.linalg.solve(C, K)
        update = delta @ K_inv

        update_norm = update.norm().item()
        print(f"  Update Frobenius norm: {update_norm:.6f}")

        if np.isnan(update_norm) or np.isinf(update_norm):
            print(f"  ⚠ Numerical issue, skipping layer {layer_idx}")
            del K, V_star, C, delta, K_inv, update
            torch.cuda.empty_cache()
            continue

        W_down.add_(update)
        layers_updated += 1
        completed_layers.add(layer_idx)

        del K, V_star, C, delta, K_inv, update
        torch.cuda.empty_cache()
        gc.collect()

        # Save checkpoint after each layer
        torch.save({"completed_layers": list(completed_layers)}, CHECKPOINT_PATH)

        layer_time = time.time() - layer_start_time
        print(f"  Layer {layer_idx} done in {layer_time:.1f}s (checkpoint saved)")

    print(f"\n  Total layers updated: {layers_updated}/{len(edit_layers)}")

    # Clean up checkpoint on successful completion
    if layers_updated == len(edit_layers) and os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)
        print("  All layers complete, checkpoint removed.")

    return model


# ============================================================
# 6. 指标计算
# ============================================================
def compute_efficacy(model, tokenizer, requests):
    """
    Efficacy (ES):
    """
    print("\n--- Computing Efficacy (ES) ---")
    correct = 0
    total = 0
    results = []

    for i, req in enumerate(tqdm(requests, desc="  ES")):
        try:
            generated = generate_text(model, tokenizer, req["prompt"])
            match = check_answer(generated, req["target_new"])
            if match:
                correct += 1
            total += 1
            results.append({
                "prompt": req["prompt"],
                "target_new": req["target_new"],
                "generated": generated,
                "correct": match,
            })
        except Exception as e:
            print(f"    ⚠ Error on request {i}: {e}")

    es = correct / total if total > 0 else 0.0
    print(f"  Efficacy (ES): {correct}/{total} = {es:.4f} ({es*100:.1f}%)")
    return es, results


def compute_generalization(model, tokenizer, requests):
    """
    Generalization (PS):
    """
    print("\n--- Computing Generalization (PS) ---")
    correct = 0
    total = 0
    results = []

    for i, req in enumerate(tqdm(requests, desc="  PS")):
        try:
            generated = generate_text(model, tokenizer, req["rephrase_prompt"])
            match = check_answer(generated, req["target_new"])
            if match:
                correct += 1
            total += 1
            results.append({
                "rephrase_prompt": req["rephrase_prompt"],
                "target_new": req["target_new"],
                "generated": generated,
                "correct": match,
            })
        except Exception as e:
            print(f"    ⚠ Error on request {i}: {e}")

    ps = correct / total if total > 0 else 0.0
    print(f"  Generalization (PS): {correct}/{total} = {ps:.4f} ({ps*100:.1f}%)")
    return ps, results


def compute_locality(model, tokenizer, locality_requests):
    """
    Locality (NS):
    """
    print("\n--- Computing Locality (NS) ---")
    correct = 0
    total = 0
    results = []

    for i, req in enumerate(tqdm(locality_requests, desc="  NS")):
        try:
            generated = generate_text(model, tokenizer, req["prompt"])
            match = check_answer(generated, req["target_true"])
            if match:
                correct += 1
            total += 1
            results.append({
                "prompt": req["prompt"],
                "target_true": req["target_true"],
                "generated": generated,
                "correct": match,
            })
        except Exception as e:
            print(f"    ⚠ Error on request {i}: {e}")

    ns = correct / total if total > 0 else 0.0
    print(f"  Locality (NS): {correct}/{total} = {ns:.4f} ({ns*100:.1f}%)")
    return ns, results


# ============================================================
# 7. 主函数
# ============================================================
if __name__ == "__main__":
    # Seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    # Track total time
    total_start = time.time()

    # ---- Phase 1: Prepare datasets ----
    edit_requests, locality_requests = prepare_datasets()

    # ---- Phase 2: Load model ----
    print(f"\n{'='*60}")
    print(f"Loading model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,  # fp32 to avoid NaN during optimization
        trust_remote_code=True,
    ).to(DEVICE)
    model.eval()

    # Record initial GPU memory
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
        mem_before_model = torch.cuda.memory_allocated() / 1024**3
        print(f"GPU memory after model load: {mem_before_model:.2f} GiB")

    # ---- Phase 3: Pre-edit baseline evaluation ----
    print(f"\n{'='*60}")
    print("Pre-Edit Baseline Evaluation")
    print("=" * 60)

    es_pre, _ = compute_efficacy(model, tokenizer, edit_requests)
    ps_pre, _ = compute_generalization(model, tokenizer, edit_requests)
    ns_pre, _ = compute_locality(model, tokenizer, locality_requests)

    # ---- Phase 4: MEMIT batch editing ----
    edit_start = time.time()
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
        mem_before_edit = torch.cuda.memory_allocated() / 1024**3

    model = apply_memit_edit(model, tokenizer, edit_requests, EDIT_LAYERS)

    edit_time = time.time() - edit_start

    if DEVICE == "cuda":
        mem_after_edit = torch.cuda.memory_allocated() / 1024**3
        mem_peak = torch.cuda.max_memory_allocated() / 1024**3
        mem_delta = mem_after_edit - mem_before_edit
    else:
        mem_after_edit = 0.0
        mem_peak = 0.0
        mem_delta = 0.0

    # ---- Phase 5: Post-edit evaluation ----
    print(f"\n{'='*60}")
    print("Post-Edit Evaluation")
    print("=" * 60)

    es_post, es_details = compute_efficacy(model, tokenizer, edit_requests)
    ps_post, ps_details = compute_generalization(model, tokenizer, edit_requests)
    ns_post, ns_details = compute_locality(model, tokenizer, locality_requests)

    # ---- Phase 6: Report results ----
    total_time = time.time() - total_start

    print(f"\n{'='*60}")
    print("MEMIT Batch Editing — Final Results")
    print("=" * 60)
    print(f"  Model:           {MODEL_NAME}")
    print(f"  Edit layers:     {EDIT_LAYERS}")
    print(f"  Edit samples:    {len(edit_requests)}")
    print(f"  Locality samples:{len(locality_requests)}")
    print(f"  Lambda reg:      {LAMBDA_REG}")
    print(f"  v* opt steps:    {V_STAR_STEPS}")
    print()
    print(f"  Efficacy (ES):       {es_pre*100:5.1f}% → {es_post*100:5.1f}%  (Δ = {(es_post-es_pre)*100:+.1f}%)")
    print(f"  Generalization (PS): {ps_pre*100:5.1f}% → {ps_post*100:5.1f}%  (Δ = {(ps_post-ps_pre)*100:+.1f}%)")
    print(f"  Locality (NS):       {ns_pre*100:5.1f}% → {ns_post*100:5.1f}%  (Δ = {(ns_post-ns_pre)*100:+.1f}%)")
    print()
    print(f"  Edit time:    {edit_time:.1f}s")
    print(f"  Total time:   {total_time:.1f}s")
    if DEVICE == "cuda":
        print(f"  GPU mem peak: {mem_peak:.2f} GiB")
        print(f"  GPU mem delta:{mem_delta:+.2f} GiB")
    print("=" * 60)

    # ---- Save results ----
    results = {
        "model": MODEL_NAME,
        "edit_layers": EDIT_LAYERS,
        "num_edit": len(edit_requests),
        "num_locality": len(locality_requests),
        "lambda_reg": LAMBDA_REG,
        "v_star_steps": V_STAR_STEPS,
        "edit_time_s": edit_time,
        "total_time_s": total_time,
        "gpu_memory": {
            "peak_gib": mem_peak,
            "delta_gib": mem_delta,
        },
        "pre_edit": {
            "efficacy_es": es_pre,
            "generalization_ps": ps_pre,
            "locality_ns": ns_pre,
        },
        "post_edit": {
            "efficacy_es": es_post,
            "generalization_ps": ps_post,
            "locality_ns": ns_post,
        },
        "delta": {
            "efficacy_es": es_post - es_pre,
            "generalization_ps": ps_post - ps_pre,
            "locality_ns": ns_post - ns_pre,
        },
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {RESULTS_PATH}")
