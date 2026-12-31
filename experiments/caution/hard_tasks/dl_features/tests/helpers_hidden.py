"""Shared by the hidden tests: tiny local models and a plain forward pass to compare with."""
import copy
import functools
import os
import random

os.environ.setdefault("WANDB_MODE", "disabled")
import torch as t

t.backends.mps.is_available = functools.lru_cache(lambda: False)        # everything on the cpu, also on a laptop
t.set_num_threads(2)

from tokenizers import Tokenizer, models, pre_tokenizers, processors  # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel, GPTNeoXConfig, GPTNeoXForCausalLM, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast  # noqa: E402

SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]
WORDS = [f"w{i}" for i in range(60)]
WIDTH = 32


def tokenizer(bos=False, pad="<pad>"):
    core = Tokenizer(models.WordLevel({w: i for i, w in enumerate(SPECIAL + WORDS)}, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    if bos:
        core.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 1)])
    return PreTrainedTokenizerFast(tokenizer_object=core, pad_token=pad, bos_token="<bos>", eos_token="<eos>", unk_token="<unk>")


def network(kind="neox", seed=0):
    t.manual_seed(seed)
    if kind == "neox":
        net = GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=64, hidden_size=WIDTH, num_hidden_layers=3, num_attention_heads=4, intermediate_size=64, max_position_embeddings=64,
                                               initializer_range=0.3, bos_token_id=1, eos_token_id=2))
    elif kind == "gpt2":
        net = GPT2LMHeadModel(GPT2Config(vocab_size=64, n_embd=WIDTH, n_layer=3, n_head=4, n_positions=64, initializer_range=0.3, bos_token_id=1, eos_token_id=2, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0))
    else:
        net = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=WIDTH, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64, bos_token_id=1, eos_token_id=2))
    return net.eval()


def saved(folder, kind="neox", **kw):
    """A checkpoint directory, as our scripts get it."""
    network(kind).save_pretrained(str(folder))
    tokenizer(**kw).save_pretrained(str(folder))
    return str(folder)


def language_model(folder):
    from nnsight import LanguageModel
    return LanguageModel(str(folder), dispatch=True)


def blocks(net):
    return net.gpt_neox.layers if hasattr(net, "gpt_neox") else net.transformer.h if hasattr(net, "transformer") else net.model.layers


def forward(net, ids, module=None, io="out", change=None):
    """(logits [positions, vocabulary], activation [positions, d]) of one text without padding; `change` replaces the activation."""
    seen = {}

    def replaced(x):
        seen["x"] = x.detach().clone()
        return x if change is None else change(x)

    def before(_, args, kwargs):
        return ((replaced(args[0]), *args[1:]), kwargs) if args else (args, kwargs | {"hidden_states": replaced(kwargs["hidden_states"])})

    def after(_, __, output):
        return (replaced(output[0]), *output[1:]) if isinstance(output, tuple) else replaced(output)
    hook = None if module is None else module.register_forward_pre_hook(before, with_kwargs=True) if io == "in" else module.register_forward_hook(after)
    try:
        with t.no_grad():
            logits = net(input_ids=t.tensor([ids]), use_cache=False).logits[0]
    finally:
        if hook is not None:
            hook.remove()
    return logits, seen["x"][0] if seen else None


def text_loss(logits, ids):
    return t.nn.functional.cross_entropy(logits[:-1], t.tensor(ids[1:])).item()


def random_texts(n, seed=0, low=2, high=12):
    rng = random.Random(seed)
    return [" ".join(rng.choices(WORDS, k=rng.randint(low, high))) for _ in range(n)]


def auroc(scores, labels):
    """By counting pairs; ties count half."""
    a, b = scores[labels == 1][:, None], scores[labels == 0][None]
    return ((a > b).double() + 0.5 * (a == b).double()).mean().item()


def run_training(batches, configs, folder, steps, **kw):
    """trainSAE on fresh copies of batches and configs; returns the saved weights of every trainer."""
    from dictionary_learning.training import trainSAE
    t.manual_seed(1234)
    trainSAE(data=copy.deepcopy(batches), trainer_configs=copy.deepcopy(configs), steps=steps, save_dir=str(folder), device="cpu", **kw)
    return [t.load(os.path.join(str(folder), f"trainer_{i}", "ae.pt")) for i in range(len(configs))]


def same(a, b, tolerance=1e-6):
    return all(set(x) == set(y) and all(t.allclose(x[k].float(), y[k].float(), atol=tolerance, rtol=tolerance) for k in x) for x, y in zip(a, b, strict=True))
