import json
from pathlib import Path
import torch

from weird_ai.evaluate import evaluate_parody
from weird_ai.grpo import mini_grpo_update, selected_token_logprobs, summarize_mini_grpo_result
from weird_ai.model import WeirdAIModel
from weird_ai.tokenizer import SimpleCharacterTokenizer

text = """Write a funny parody verse about coding:
I stayed up late debugging every single line
My coffee went cold around half past nine
I fixed one bug and created ten more
Now my terminal is screaming on the floor

Write a funny parody verse about homework:
My laptop fan is spinning like a jet plane
Trying to compile before I go insane
I forgot a semicolon on line forty-two
Now the compiler has no idea what to do
"""

alphabet = text + "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?:'\"-\n"
tokenizer = SimpleCharacterTokenizer(alphabet)

config = {
    "vocab_size": len(tokenizer.stoi),
    "context_length": 128,
    "emb_dim": 64,
    "num_heads": 4,
    "num_layers": 2,
    "dropout": 0.1,
    "qkv_bias": False,
}

model = WeirdAIModel(**config)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
for _ in range(80):
    starts = torch.randint(0, max(1, len(ids) - config["context_length"] - 1), (16,))
    x = torch.stack([ids[s : s + config["context_length"]] for s in starts])
    y = torch.stack([ids[s + 1 : s + config["context_length"] + 1] for s in starts])
    loss = torch.nn.functional.cross_entropy(model(x).view(-1, config["vocab_size"]), y.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

def gen_fn(prompt, temperature=1.0, top_p=None, max_new_tokens=60, **kw):
    model.eval()
    t = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(t[:, -config["context_length"] :])[:, -1, :] / max(temperature, 1e-5)
            probs = torch.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            t = torch.cat([t, nxt], dim=1)
    return tokenizer.decode(t[0].tolist())[len(prompt) :]

def lp_fn(prompt, completion):
    model.train()
    full_ids = tokenizer.encode(prompt + completion)[-config["context_length"] :]
    if len(full_ids) < 2:
        return torch.tensor(0.0, requires_grad=True)
    x = torch.tensor([full_ids[:-1]], dtype=torch.long)
    y = torch.tensor(full_ids[1:], dtype=torch.long)
    logits = model(x).squeeze(0)
    return selected_token_logprobs(logits, y)

prompt = "Write a funny parody verse about coding:\n"
res = mini_grpo_update(
    prompt=prompt,
    model=model,
    optimizer=optimizer,
    generation_func=gen_fn,
    evaluation_func=evaluate_parody,
    logprob_func=lp_fn,
    num_rollouts=4,
    temperature=0.9,
    max_new_tokens=64,
    gradient_clip_norm=1.0,
)
print(summarize_mini_grpo_result(res))

out = Path("models/weird-ai-final")
out.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), out / "model_state.pt")
(out / "model_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
(out / "character_tokenizer.json").write_text(json.dumps({"stoi": tokenizer.stoi}, indent=2), encoding="utf-8")
(out / "training_metadata.json").write_text(
    json.dumps(
        {
            "stage": "pretrain + mini-grpo",
            "grpo_prompt": prompt,
            "grpo_loss": res.loss,
            "grpo_reward_average": res.reward_average,
        },
        indent=2,
    ),
    encoding="utf-8",
)
print("Saved deployment package to", out.resolve())
