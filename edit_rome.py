import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import os

# ============================================================
# 1. 基础配置
# ============================================================
MODEL_NAME = "Qwen/Qwen2.5-0.5B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LAYER = 14  # 编辑的层数
OPTIM_STEPS = 40  # 寻找最优 v* 的迭代次数
LR = 0.1  # 优化学习率


DEFAULT_REQUESTS = [
    {
        "prompt": "The capital of France is",
        "subject": "France",
        "target_new": "London",
        "rephrase_prompt": "What is the capital city of France? It is",
        "locality_prompt": "The capital of Italy is",
        "locality_ground_truth": "Rome"
    },
    {
        "prompt": "Steve Jobs is the founder of",
        "subject": "Steve Jobs",
        "target_new": "Microsoft",
        "rephrase_prompt": "Which company was founded by Steve Jobs? It was",
        "locality_prompt": "Bill Gates is the founder of",
        "locality_ground_truth": "Microsoft"
    }
]


# ============================================================
# 2. 工具函数
# ============================================================
def find_subject_last_idx(prompt, subject, tok):
    """基于字符偏移定位 subject 最后一个 token 的位置"""
    encoded = tok(prompt, return_offsets_mapping=True, add_special_tokens=False)
    offsets = encoded["offset_mapping"]
    start_char = prompt.find(subject)
    if start_char == -1:
        raise ValueError(f"找不到主语: '{subject}'")

    for i, (tok_start, tok_end) in enumerate(offsets):
        if tok_start <= start_char + len(subject) - 1 < tok_end:
            return i
    raise ValueError("无法通过 offset mapping 定位 token")


def generate_text(model, tokenizer, prompt, max_new=15):
    """文本生成辅助函数"""
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output = model.generate(
            **inputs, max_new_tokens=max_new, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )
    return tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)


def check_answer(generated, target):
    """简单的字符串匹配，检查生成的文本是否包含目标答案"""
    return target.strip().lower() in generated.lower()


# ============================================================
# 3. 评估指标模块
# ============================================================
def evaluate_metrics(model, tokenizer, requests, phase=""):
    """
    计算 ES (Efficacy), PS (Generalization), NS (Locality)
    """
    print(f"\n[{phase}] 正在计算评估指标...")
    es_correct, ps_correct, ns_correct = 0, 0, 0
    valid_ps, valid_ns = 0, 0

    for req in requests:
        # 1. 计算 ES (编辑成功率)
        es_gen = generate_text(model, tokenizer, req["prompt"])
        if check_answer(es_gen, req["target_new"]):
            es_correct += 1

        # 2. 计算 PS (泛化性)
        if "rephrase_prompt" in req and req["rephrase_prompt"]:
            valid_ps += 1
            ps_gen = generate_text(model, tokenizer, req["rephrase_prompt"])
            if check_answer(ps_gen, req["target_new"]):
                ps_correct += 1

        # 3. 计算 NS (局部性)
        if "locality_prompt" in req and "locality_ground_truth" in req:
            valid_ns += 1
            ns_gen = generate_text(model, tokenizer, req["locality_prompt"])
            if check_answer(ns_gen, req["locality_ground_truth"]):
                ns_correct += 1

    total_es = len(requests)
    es_score = es_correct / total_es if total_es > 0 else 0
    ps_score = ps_correct / valid_ps if valid_ps > 0 else 0
    ns_score = ns_correct / valid_ns if valid_ns > 0 else 0

    print(f"  ➜ 编辑成功率 (ES): {es_score:.2%} ({es_correct}/{total_es})")
    if valid_ps > 0:
        print(f"  ➜ 泛化性     (PS): {ps_score:.2%} ({ps_correct}/{valid_ps})")
    else:
        print("  ➜ 泛化性     (PS): 数据缺失，跳过")

    if valid_ns > 0:
        print(f"  ➜ 局部性     (NS): {ns_score:.2%} ({ns_correct}/{valid_ns})")
    else:
        print("  ➜ 局部性     (NS): 数据缺失，跳过")

    return {"es": es_score, "ps": ps_score, "ns": ns_score}


# ============================================================
# 4. 核心编辑函数
# ============================================================
def apply_rome_edit(model, tokenizer, request, layer_idx):
    prompt, subject, target_new = request['prompt'], request['subject'], request['target_new']
    target_layer_mlp = model.model.layers[layer_idx].mlp

    print(f"\n[{prompt}] ➜ [{target_new}]")
    print(f"  编辑前输出: {generate_text(model, tokenizer, prompt)}")

    # --- 步骤 1: 提取输入 u 和键 k ---
    mlp_input = []

    def get_mlp_input(module, inp, out):
        mlp_input.append(inp[0].detach())

    handle_in = target_layer_mlp.register_forward_hook(get_mlp_input)
    encoded_prompt = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        model(**encoded_prompt)
    handle_in.remove()

    subj_idx = find_subject_last_idx(prompt, subject, tokenizer)
    u = mlp_input[0][0, subj_idx].clone()

    with torch.no_grad():
        # SwiGLU 的 k 计算逻辑
        k = (F.silu(target_layer_mlp.gate_proj(u)) * target_layer_mlp.up_proj(u)).clone()
    W_down = target_layer_mlp.down_proj.weight.data
    orig_output = (W_down @ k).detach().clone()

    # --- 步骤 2: 优化目标 v* ---
    target_str = " " + target_new.strip()
    encoded_full = tokenizer(prompt + target_str, return_tensors="pt").to(DEVICE)
    prompt_len = encoded_prompt.input_ids.shape[1]
    target_labels = encoded_full.input_ids[0, prompt_len:]

    v = nn.Parameter(orig_output.clone())
    optimizer = torch.optim.Adam([v], lr=LR)

    def intervention_hook(module, input, output):
        mask = torch.zeros_like(output)
        mask[0, subj_idx, :] = 1.0
        return output * (1 - mask) + v.unsqueeze(0) * mask

    handle_intervene = target_layer_mlp.register_forward_hook(intervention_hook)

    try:
        for step in range(OPTIM_STEPS):
            optimizer.zero_grad()
            out = model(**encoded_full)
            pred_logits = out.logits[0, prompt_len - 1: encoded_full.input_ids.shape[1] - 1, :]
            loss = F.cross_entropy(pred_logits, target_labels)

            if torch.isnan(loss) or torch.isinf(loss):
                print("  ❌ 优化出现 NaN，中断！")
                break

            loss.backward()
            optimizer.step()
    finally:
        handle_intervene.remove()  # 确保发生异常也能移除 hook

    v_star = v.detach()

    # --- 步骤 3: 秩一更新写入权重 ---
    with torch.no_grad():
        norm_sq = torch.dot(k, k) + 1e-8
        delta = (v_star - orig_output) / norm_sq
        update_matrix = torch.outer(delta, k)
        target_layer_mlp.down_proj.weight.add_(update_matrix)  # 累加到现有权重上

    post_output = generate_text(model, tokenizer, prompt)
    success = target_new.strip().lower() in post_output.lower()
    print(f"  编辑后输出: {post_output} {'(✅ 成功)' if success else '(❌ 失败)'}")


# ============================================================
# 5. 主程序
# ============================================================
if __name__ == "__main__":
    # 1. 读取数据
    if os.path.exists("rome.json"):
        edit_requests = json.load(open("rome.json", "r", encoding="utf-8"))
        print(f"📄 从 JSON 文件加载了 {len(edit_requests)} 条编辑请求。")
    else:
        edit_requests = DEFAULT_REQUESTS
        print("⚠️ 未找到 JSON 文件，使用默认测试列表。")

    # 2. 加载模型 (统一 fp32 防止优化时 NaN)
    print(f"\n⏳ 正在加载模型 {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        trust_remote_code=True
    ).to(DEVICE)
    model.eval()

    # 3. 编辑前指标评估
    print("\n" + "=" * 50)
    print("📊 阶段 1: 编辑前基线评估 (Pre-Edit)")
    print("=" * 50)
    pre_metrics = evaluate_metrics(model, tokenizer, edit_requests, phase="编辑前")

    # 4. 执行编辑操作 (保留原有的打印输出)
    print("\n" + "=" * 50)
    print("🚀 阶段 2: 开始批量注入知识 (Sequential ROME)")
    print("=" * 50)
    for i, req in enumerate(edit_requests):
        print(f"\n➤ 任务 {i + 1}/{len(edit_requests)}")
        if 'subject' not in req:
            req['subject'] = req['prompt']
        apply_rome_edit(model, tokenizer, req, layer_idx=LAYER)

    # 5. 编辑后指标评估
    print("\n" + "=" * 50)
    print("📊 阶段 3: 编辑后结果评估 (Post-Edit)")
    print("=" * 50)
    post_metrics = evaluate_metrics(model, tokenizer, edit_requests, phase="编辑后")

    # 6. 最终对比结算输出
    print("\n" + "=" * 50)
    print("📈 最终结算面板 (Final Evaluation Report)")
    print("=" * 50)
    print(f"{'指标 (Metric)':<25} | {'编辑前 (Pre)':<10} | {'编辑后 (Post)':<10} | {'变化量 (Delta)'}")
    print("-" * 65)

    es_delta = post_metrics['es'] - pre_metrics['es']
    ps_delta = post_metrics['ps'] - pre_metrics['ps']
    ns_delta = post_metrics['ns'] - pre_metrics['ns']

    print(
        f"{'编辑成功率 (Efficacy, ES)':<21} | {pre_metrics['es'] * 100:>6.2f}%   | {post_metrics['es'] * 100:>6.2f}%   | {es_delta * 100:>+7.2f}%")
    print(
        f"{'泛化性 (Generalization, PS)':<17} | {pre_metrics['ps'] * 100:>6.2f}%   | {post_metrics['ps'] * 100:>6.2f}%   | {ps_delta * 100:>+7.2f}%")
    print(
        f"{'局部性 (Locality, NS)':<21} | {pre_metrics['ns'] * 100:>6.2f}%   | {post_metrics['ns'] * 100:>6.2f}%   | {ns_delta * 100:>+7.2f}%")
    print("=" * 65 + "\n")