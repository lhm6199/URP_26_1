from transformers import AutoTokenizer, AutoModel

model_path = "/content/diffusion_llm/llada_kv_test/model"

tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
