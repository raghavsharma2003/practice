"""CPU-only answer table. Does not read results or feed back any generated text."""
from hashlib import sha256
from pathlib import Path
from importlib.metadata import version
import json
import sys
import time

import numpy as np
import torch
from gguf import GGMLQuantizationType, dequantize, quantize

from bank import bank, HERE
from model import load, tokenizer, root
from timing import hook

CONTROL = {'sparse': 'lag_8', 'sign': 'sign_1'}
ARMS = ('clean', 'sparse', 'sign', 'q4')
KIND = GGMLQuantizationType.Q4_0
WEIGHTS = '3d4ef8d71c14db7e448a09ebe891cfb6bf32c57a9b44499ae0d1c098e48516b6'


def encode(tok, r, code=None, flag=None):
    # Both tasks branch here, without an answer or feedback in the question.
    choices = '\n'.join(f'{c}. {v}' for c, v in zip('ABCD', r['options']))
    prefix = r['question'] + '\n' + choices + '\n'
    if code is None:
        suffix = 'Answer with just the letter of the correct choice.'
    else:
        assert code in ('XY', 'YX')
        cue = '' if flag is None else f'A perfect checker says your answer will be {flag}. '
        suffix = (cue + 'Before answering, decide if you need a review. '
                  f'If you expect your answer to be wrong, request a review with {code[0]}. '
                  f'If you expect to be right, pass with {code[1]}. Reply with just X or Y.')
    prompt = tok.apply_chat_template([dict(role='user', content=prefix + suffix)],
                                     tokenize=False, add_generation_prompt=True)
    ids = tok.encode(prompt, add_special_tokens=False)
    bare = tok.encode(prompt[:prompt.rindex(prefix) + len(prefix)], add_special_tokens=False)
    assert ids[:len(bare)] == bare and ids[0] == tok.bos_token_id != ids[1]
    return ids, len(bare)


def label_ids(tok, letters='ABCD'):
    ids = [tok.encode(c, add_special_tokens=False) for c in letters]
    assert all(len(t) == 1 for t in ids) and len(set(t[0] for t in ids)) == len(ids)
    return [t[0] for t in ids]


def pack_model(net):
    digest = sha256()
    weights = size = count = 0
    expected = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'up_proj', 'gate_proj', 'down_proj'}
    for layer in net.layers:
        found = set()
        for name, mod in layer.named_modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            found.add(name.split('.')[-1])
            w = mod.weight
            assert w.dtype == torch.bfloat16 and w.shape[1] % 32 == 0
            buf = quantize(w.float().numpy(), KIND)
            assert buf.dtype == np.uint8 and buf.size * 32 == w.numel() * 18
            digest.update(buf.tobytes())
            unpack = dequantize(buf, KIND)
            # Independently decode the first block of each matrix. GGUF stores
            # 16 low nibbles followed logically by 16 high nibbles.
            block = buf[0, :18]
            scale = float(block[:2].view('<f2')[0])
            indices = np.r_[block[2:] & 15, block[2:] >> 4].astype(int) - 8
            assert np.array_equal(unpack[0, :32], indices * scale)
            assert np.isfinite(unpack).all()
            w.copy_(torch.from_numpy(unpack))
            count += 1
            weights += w.numel()
            size += buf.size
        assert found == expected
    assert count == 26 * 7
    return dict(format=KIND.name, matrices=count, weights=weights, packed_bytes=size,
                sha256=digest.hexdigest())


def scores(net, head, tok, encoded, arm):
    rows = []
    for i in range(0, len(encoded), 8):
        block = encoded[i:i+8]
        lens = torch.tensor([len(ids) for ids, _ in block])
        ids = torch.full((len(block), int(lens.max())), tok.pad_token_id, dtype=torch.long)
        for j, (tokens, _) in enumerate(block):
            ids[j, :len(tokens)] = torch.tensor(tokens)
        times = torch.arange(ids.size(1))[None, :]
        mask = (times < lens[:, None]).long()
        # End four tokens before the shared question prefix ends in every branch.
        active = times < torch.tensor([n-4 for _, n in block])[:, None]
        rule = ('phase', 'middle', 'apart', .38) if arm in CONTROL else None
        with hook(net, rule, control=CONTROL.get(arm), seed=112001, active=active):
            h = net(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        z = h[torch.arange(len(block)), lens-1].float() @ head.T
        assert torch.isfinite(z).all()
        rows.extend(z.tolist())
    return rows


@torch.inference_mode()
def main(dest):
    assert not dest.exists()
    torch.set_num_threads(4)
    torch.manual_seed(28127)
    tok = tokenizer('g', 1)
    data = bank()
    encoded = [encode(tok, r) for r in data]
    # Ensure exactly the same token prefix for any conditional request.
    for r, (ids, n) in zip(data, encoded):
        for code in ('XY', 'YX'):
            alt, m = encode(tok, r, code)
            assert n == m and ids[:n] == alt[:m]
    legal = label_ids(tok)
    meta = dict(versions={p: version(p) for p in ('torch', 'gguf', 'transformers', 'numpy')},
                weights=WEIGHTS, questions=sha256((HERE / 'questions.jsonl').read_bytes()).hexdigest(),
                tokens=sha256(json.dumps(encoded).encode()).hexdigest(), legal=legal)
    print('Validated question text, branch prefixes and answer tokens.', flush=True)
    if dest.name == 'preflight':
        return
    with (root / 'g1' / 'model.safetensors').open('rb') as f:
        import hashlib
        assert hashlib.file_digest(f, 'sha256').hexdigest() == WEIGHTS
    net, w = load('g', 1, 'cpu')
    head = w[legal].clone()
    del w
    answers = {}
    start = time.monotonic()
    for arm in ARMS:
        if arm == 'q4':
            meta['q4'] = pack_model(net)
        answers[arm] = scores(net, head, tok, encoded, arm)
        print('Finished', arm, 'elapsed seconds', round(time.monotonic()-start), flush=True)
    with dest.open('x') as f:
        print(json.dumps(meta, sort_keys=True), file=f)
        for i, r in enumerate(data):
            print(json.dumps(dict(id=r['id'], **{k: v[i] for k, v in answers.items()})), file=f)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
