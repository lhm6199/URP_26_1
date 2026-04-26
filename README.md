# URP_26_1
diffusionLLM

## LLaDA KV Test 실행

### 1. 환경 설정

`llada_kv_test`는 LLaDA-8B 모델을 로드하므로 CUDA GPU 환경을 권장한다.

```bash
cd URP_26_1
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

CUDA 버전에 맞는 PyTorch wheel이 필요하면 PyTorch를 먼저 설치한 뒤 나머지 패키지를 설치한다.

```bash
# 예시: CUDA wheel은 사용하는 CUDA 버전에 맞게 PyTorch 공식 명령으로 설치
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. KV metric 수집 실행

기본 실행 파일은 `llada_kv_test/generate.py`이다. 아래 명령은 LLaDA-8B-Instruct로 샘플 수학 문제를 생성하면서 step/layer별 KV metric을 `kv_metrics.pt`로 저장한다.

```bash
cd URP_26_1/llada_kv_test
python generate.py
```

`generate.py` 안의 프롬프트는 다음 부분을 바꿔서 실험한다.

```python
prompts = [
    "Lily can run 12 kilometers per hour for 4 hours. "
    "After that, she runs 6 kilometers per hour. "
    "How many kilometers can she run in 8 hours?"
]
```

여러 프롬프트를 한 번에 돌리고 싶으면 리스트에 문장을 추가한다.

```python
prompts = [
    "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. How many kilometers can she run in 8 hours?",
    "Joy can read 8 pages of a book in 20 minutes. How many hours will it take her to read 120 pages?",
    "Randy has 60 mango trees on his farm. He also has 5 less than half as many coconut trees as mango trees. How many trees does Randy have in all on his farm?",
]
```

### 3. 생성 설정

`generate.py`의 `generate(...)` 호출부에서 diffusion step, 생성 길이, block 길이, KV metric 저장 경로를 조정한다.

```python
out = generate(
    model,
    input_ids,
    attention_mask,
    steps=128,
    gen_length=128,
    block_length=32,
    temperature=0.,
    cfg_scale=0.,
    remasking="low_confidence",
    collect_kv_metrics=True,
    kv_metrics_save_path="kv_metrics.pt",
)
```

주의할 점:

- `gen_length % block_length == 0`이어야 한다.
- `steps`는 `gen_length / block_length`로 나누어떨어져야 한다.
- `collect_kv_metrics=True`를 켜야 시각화에 필요한 metric이 저장된다.

### 4. KV metric 시각화

`kv_metrics.pt`가 생성된 뒤 아래 명령으로 heatmap, layer mean, step mean, CSV를 저장한다.

```bash
cd URP_26_1/llada_kv_test
python plot_kv_matrix.py kv_metrics.pt --output-dir kv_metric_plots
```

생성되는 주요 파일:

- `kv_metric_plots/key_cos_sim_heatmap.png`
- `kv_metric_plots/value_cos_sim_heatmap.png`
- `kv_metric_plots/kv_cos_sim_heatmap.png`
- `kv_metric_plots/cached_token_count_heatmap.png`
- `kv_metric_plots/*_layer_mean.png`
- `kv_metric_plots/*_step_mean.png`
- `kv_metric_plots/*.csv`

특정 metric만 시각화하려면 `--metrics`를 사용한다.

```bash
python plot_kv_matrix.py kv_metrics.pt \
  --output-dir kv_metric_plots \
  --metrics key_cos_sim value_cos_sim kv_cos_sim
```

### 5. 시각화 해석용 프롬프트

시각화 결과를 분석할 때 아래 내용을 프롬프트로 사용한다.

```text
다음은 LLaDA diffusion decoding 중 step별, layer별 KV cache 변화량을 측정한 결과이다.

입력 자료:
- key_cos_sim_heatmap.png: denoising step x layer별 Key cosine similarity
- value_cos_sim_heatmap.png: denoising step x layer별 Value cosine similarity
- kv_cos_sim_heatmap.png: Key/Value 평균 cosine similarity
- cached_token_count_heatmap.png: 각 step/layer에서 cache 대상으로 남은 token 수
- *_layer_mean.png: layer별 평균 metric
- *_step_mean.png: step별 평균 metric
- CSV 파일: 각 metric의 원본 수치

분석 목표:
1. step이 진행될수록 KV similarity가 안정화되는지 설명한다.
2. shallow layer와 deep layer 사이에 KV 변화 패턴 차이가 있는지 비교한다.
3. similarity가 낮은 step/layer 구간을 찾아 cache reuse가 위험한 구간으로 표시한다.
4. cached_token_count와 KV similarity 사이의 관계를 설명한다.
5. 어떤 layer 또는 step에서 KV cache를 적극적으로 재사용할 수 있을지 제안한다.

출력 형식:
- 핵심 관찰 3개
- cache reuse 가능 구간
- cache reuse 주의 구간
- 추가로 확인해야 할 실험
```
