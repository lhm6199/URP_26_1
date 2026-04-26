# 환경 변수
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true

# 설정
task=humaneval
length=256
block_length=1024   # <- 핵심: elastic cache의 window와 맞춤
num_fewshot=0

# diffusion step 계산 (baseline도 동일하게 맞춤)
steps=$((length / block_length))

# 모델
model='GSAI-ML/LLaDA-8B-Base'

CUDA_VISIBLE_DEVICES=0 accelerate launch eval_llada.py \
  --tasks ${task} \
  --num_fewshot ${num_fewshot} \
  --confirm_run_unsafe_code \
  --model llada_dist \
  --batch_size 1 \
  --model_args model_path=${model},gen_length=${length},steps=${steps},block_length=${block_length},show_speed=True \
  --output_path evals_results/baseline/humaneval-ns0-${length}-block${block_length} \
  --log_samples