import json, torch
from transformers import AutoTokenizer, LlamaForCausalLM, LlamaConfig

ASNA_DIR = "./ASNA"
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading...")

tokenizer = AutoTokenizer.from_pretrained("./ASNA")
config = LlamaConfig(
    vocab_size=49152,
    hidden_size=960,
    intermediate_size=2560,
    num_hidden_layers=32,
    num_attention_heads=15,
    num_key_value_heads=5,
    hidden_act="silu",
    max_position_embeddings=8192,
    rms_norm_eps=1e-5,
    rope_theta=100000.0,
    tie_word_embeddings=True,
)

model = LlamaForCausalLM.from_pretrained(
    ASNA_DIR,
    config=config,
    torch_dtype=torch.bfloat16,
    ignore_mismatched_sizes=False,
).to(device)
model.eval()
print("Ready.\n")

while True:
    try:
        prompt = input("Prompt: ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not prompt:
        continue
    inputs = tokenizer.encode(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            inputs, max_new_tokens=200,
            temperature=0.8, top_p=0.95, do_sample=True
        )
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
    print()