from transformers import pipeline

model_id = "openai/gpt-oss-120b"

pipe = pipeline(
    "text-generation",
    model=model_id,
    torch_dtype="auto",
    device_map="auto",  # 단일 H100/MI300X에서 자동 매핑
)

messages = [
    {"role": "system", "content": "You are a helpful assistant. Reasoning: medium"},
    {"role": "user", "content": "한 문단으로 양자역학을 쉽게 설명해줘."},
]

out = pipe(messages, max_new_tokens=256)
print(out[0]["generated_text"][-1])

