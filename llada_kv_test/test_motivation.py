import torch
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM


captured_k = {}
captured_v = {}


def get_k_hook(layer_idx):
    def hook(module, inputs, output):
        captured_k[layer_idx] = output.detach().float().cpu()
    return hook


def get_v_hook(layer_idx):
    def hook(module, inputs, output):
        captured_v[layer_idx] = output.detach().float().cpu()
    return hook


def find_proj_modules(model):
    k_proj_modules = []
    v_proj_modules = []

    for name, module in model.named_modules():
        if name.endswith("k_proj"):
            k_proj_modules.append((name, module))
        elif name.endswith("v_proj"):
            v_proj_modules.append((name, module))

    return k_proj_modules, v_proj_modules


def positionwise_kv_similarity(curr_k, prev_k, curr_v, prev_v, pos_start, pos_end):
    """
    curr_k, prev_k: [batch, seq, hidden] 형태라고 가정
    curr_v, prev_v: [batch, seq, hidden]

    prompt 제외 generation 영역만 position별 cosine similarity 계산 후 평균.
    """

    curr_k = curr_k[:, pos_start:pos_end, :]
    prev_k = prev_k[:, pos_start:pos_end, :]
    curr_v = curr_v[:, pos_start:pos_end, :]
    prev_v = prev_v[:, pos_start:pos_end, :]

    curr_k = curr_k.reshape(-1, curr_k.shape[-1])
    prev_k = prev_k.reshape(-1, prev_k.shape[-1])
    curr_v = curr_v.reshape(-1, curr_v.shape[-1])
    prev_v = prev_v.reshape(-1, prev_v.shape[-1])

    k_sim = torch.nn.functional.cosine_similarity(curr_k, prev_k, dim=-1).mean()
    v_sim = torch.nn.functional.cosine_similarity(curr_v, prev_v, dim=-1).mean()

    kv_sim = (k_sim + v_sim) / 2.0
    return kv_sim.item()


def draw_heatmap(data, save_path="llada_kv_similarity_heatmap.png"):
    plt.figure(figsize=(12, 6))
    sns.heatmap(
        data,
        cmap="viridis",
        cbar_kws={"label": "KV Cosine Similarity"},
        xticklabels=5,
        yticklabels=10,
        vmin=0.90,
        vmax=1.00,
    )
    plt.title("LLaDA KV States Cosine Similarity")
    plt.xlabel("Layer Index")
    plt.ylabel("Denoising Step")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Heatmap saved to: {save_path}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "GSAI-ML/LLaDA-8B-Instruct"

    print(f"[{device}] 모델 로드 중...")

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        cache_dir="./.model",
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        cache_dir="./.model",
    ).to(device).eval()

    k_proj_modules, v_proj_modules = find_proj_modules(model)

    if len(k_proj_modules) == 0 or len(v_proj_modules) == 0:
        print("k_proj 또는 v_proj를 찾지 못했습니다.")
        print("모델 구조를 확인하세요:")
        print("for name, module in model.named_modules(): print(name)")
        return

    assert len(k_proj_modules) == len(v_proj_modules)

    num_layers = len(k_proj_modules)

    print(f"총 {num_layers}개 layer의 k_proj/v_proj에 hook 등록")

    for i in range(num_layers):
        print(f"Layer {i}: K={k_proj_modules[i][0]}, V={v_proj_modules[i][0]}")

    handles = []

    for i in range(num_layers):
        _, k_module = k_proj_modules[i]
        _, v_module = v_proj_modules[i]

        handles.append(k_module.register_forward_hook(get_k_hook(i)))
        handles.append(v_module.register_forward_hook(get_v_hook(i)))

    prompt = "Lily can run 12 km/h for 4h. After that, she runs 6 km/h. How many km in 8h?"

    messages = [{"role": "user", "content": prompt}]

    prompt_formatted = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )

    original_input_ids = tokenizer(
        prompt_formatted,
        return_tensors="pt",
    ).input_ids.to(device)

    prompt_len = original_input_ids.shape[1]

    gen_len = 64
    num_steps = gen_len

    mask_id = tokenizer.mask_token_id
    if mask_id is None:
        mask_id = 126336

    mask_tokens = torch.full(
        (1, gen_len),
        mask_id,
        dtype=torch.long,
        device=device,
    )

    input_ids = torch.cat([original_input_ids, mask_tokens], dim=1)

    gen_start = prompt_len
    gen_end = prompt_len + gen_len

    drift_map = np.zeros((num_steps - 1, num_layers), dtype=np.float32)

    prev_k_store = None
    prev_v_store = None

    print(f"KV drift 측정 시작: {num_steps} steps")

    for t in range(num_steps):
        captured_k.clear()
        captured_v.clear()

        with torch.no_grad():
            outputs = model(input_ids)
            logits = outputs.logits

            gen_logits = logits[:, gen_start:gen_end, :]
            pred_tokens = torch.argmax(gen_logits, dim=-1)

            # 단순화된 denoising trajectory:
            # 왼쪽부터 하나씩 MASK를 예측 토큰으로 교체
            if t < gen_len:
                input_ids[0, gen_start + t] = pred_tokens[0, t]

        if len(captured_k) != num_layers or len(captured_v) != num_layers:
            print(f"Warning: step {t}에서 일부 K/V가 capture되지 않았습니다.")
            print(f"K: {len(captured_k)} / {num_layers}, V: {len(captured_v)} / {num_layers}")

        if prev_k_store is not None and prev_v_store is not None:
            for layer_idx in range(num_layers):
                curr_k = captured_k[layer_idx]
                prev_k = prev_k_store[layer_idx]
                curr_v = captured_v[layer_idx]
                prev_v = prev_v_store[layer_idx]

                sim = positionwise_kv_similarity(
                    curr_k=curr_k,
                    prev_k=prev_k,
                    curr_v=curr_v,
                    prev_v=prev_v,
                    pos_start=gen_start,
                    pos_end=gen_end,
                )

                drift_map[t - 1, layer_idx] = sim

        prev_k_store = {
            layer_idx: tensor.clone()
            for layer_idx, tensor in captured_k.items()
        }

        prev_v_store = {
            layer_idx: tensor.clone()
            for layer_idx, tensor in captured_v.items()
        }

        if t == 0:
            print("Step 0: 초기 KV 저장 완료")
        elif t % 10 == 0:
            print(
                f"Step {t}: "
                f"shallow L0 sim={drift_map[t - 1, 0]:.4f}, "
                f"deep L{num_layers - 1} sim={drift_map[t - 1, num_layers - 1]:.4f}"
            )

    for h in handles:
        h.remove()

    print("수집 완료. Heatmap 저장.")
    draw_heatmap(drift_map, save_path="llada_kv_similarity_heatmap.png")


if __name__ == "__main__":
    main()