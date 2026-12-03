import json
import os

import pyarrow.parquet as pq
import torch
from compressed_tensors.offload import dispatch_model
from safetensors.torch import load_file, save_file

@torch.no_grad()
def measure(model, tokenizer, validation, output, teacher=None):
    texts = pq.read_table(validation, columns=["text"])["text"].to_pylist()
    windows = int(os.environ.get("LLMC_EVAL_WINDOWS", "4"))
    token_ids = tokenizer.encode("".join(texts), add_special_tokens=False)[:windows * 256]
    tokens = torch.tensor(token_ids, dtype=torch.long).reshape(windows, 256)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    dispatch_model(model, device_memory={torch.device("cuda:0"): 12 * 2**30})
    model.eval()
    logits = []
    nll = []
    for row in tokens:
        target = row[1:].to("cuda")
        scores = model(input_ids=row.unsqueeze(0).to("cuda"), use_cache=False).logits
        log_probs = scores[0, :-1].float().log_softmax(-1)
        nll.append((-log_probs.gather(-1, target[:, None]).flatten()).cpu())
        logits.append(log_probs.cpu())
    logp = torch.cat(logits)
    nll = torch.cat(nll)
    if teacher is None:
        save_file({"logp": logp, "tokens": tokens}, str(output / "teacher.safetensors"))
        stats = {"mean_nll": nll.mean().item(), "scored_tokens": nll.numel()}
    else:
        ref = load_file(str(teacher))
        assert torch.equal(tokens, ref["tokens"])
        refp = ref["logp"]
        per_token_kl = (refp.exp() * (refp - logp)).sum(-1)
        stats = {
            "mean_full_vocab_kl": per_token_kl.mean().item(),
            "window_full_vocab_kl": per_token_kl.reshape(tokens.shape[0], -1).mean(dim=1).tolist(),
            "mean_nll": nll.mean().item(),
            "teacher_argmax_agreement": (refp.argmax(-1) == logp.argmax(-1)).float().mean().item(),
            "scored_tokens": nll.numel(),
        }
    (output / "eval.json").write_text(json.dumps(stats, indent=2) + "\n")
