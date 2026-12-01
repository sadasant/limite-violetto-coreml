"""Capture greedy Violetto v1 answers with the pinned upstream CPU model."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

from check_upstream_reference import PINS, PROMPTS, VALID_VOCAB, load_upstream


CONTEXT = 2048
EXPECTED = {
    'Compute 17 * 23.': '391',
    'Solve x^2 - 5x + 6 = 0 and give the sum of its roots.': '5',
    'Find all integer solutions of x^2 = 49.': '-7 and 7',
}


@torch.inference_mode()
def generate(model, ids, eos, prefill_sha):
    cache, chunk, generated = None, ids, []
    for prefix_length in range(len(ids), CONTEXT):
        result = model(input_ids=torch.tensor([chunk], device='cpu'), past_key_values=cache,
                       use_cache=True, logits_to_keep=1)
        cache = result.past_key_values
        if not isinstance(cache, DynamicCache) or cache.get_seq_length() != prefix_length:
            raise ValueError(f'Unexpected dynamic cache length at prefix {prefix_length}')
        row = result.logits
        if row.shape != (1, 1, 151680) or row.dtype != torch.float32 or not row.isfinite().all():
            raise ValueError(f'Invalid score row at prefix {prefix_length}')
        if not generated and hashlib.sha256(row.numpy().tobytes()).hexdigest() != prefill_sha:
            raise ValueError('Prompt prefill did not reproduce the archived upstream score hash')
        # The head has 13 padded rows that cannot be decoded by the tokenizer.
        token = int(row[0, 0, :VALID_VOCAB].argmax())
        generated.append(token)
        if token == eos:
            return generated, 'eos'
        chunk = [token]
    return generated, 'length'


def capture(snapshot):
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        raise ValueError('This reference capture requires an arm64 Mac')
    if (platform.python_version(), torch.__version__, version('transformers')) != ('3.12.9', '2.11.0', '5.6.2'):
        raise ValueError('Use the pinned phase-07 upstream environment')
    if os.environ.get('HF_HUB_OFFLINE') != '1':
        raise ValueError('Set HF_HUB_OFFLINE=1 before loading the pinned snapshot')
    torch.set_num_threads(4)
    model = load_upstream(snapshot)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, config=model.config, local_files_only=True)
    eos = model.generation_config.eos_token_id
    if eos != 151643 or eos != model.config.eos_token_id or eos != tokenizer.eos_token_id:
        raise ValueError('Expected upstream EOS agreement on token 151643')

    score_reference = PINS.with_name('primary.json')
    prefill_hashes = {r['case']: r['upstream_sha256'] for r in json.loads(score_reference.read_text())['rows']}
    cases = []
    for i, case in enumerate(json.loads(PROMPTS.read_text())['cases']):
        name = f'prompt{i}'
        ids = case['input_ids']
        rendered = tokenizer.apply_chat_template(case['messages'], add_generation_prompt=True,
                                                  tokenize=True, return_dict=True)
        if rendered['input_ids'] != ids or not 0 < len(ids) < CONTEXT:
            raise ValueError(f'Unexpected prompt IDs or length for {name}')
        prefill_sha = prefill_hashes[f'{name}_s0']
        generated, stop = generate(model, ids, eos, prefill_sha)
        text = tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        body_ids = generated[:-1] if stop == 'eos' else generated
        body = tokenizer.decode(body_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        _, think_closed, answer = body.rpartition('</think>')
        prompt = case['messages'][-1]['content']
        cases.append(dict(case=name, prompt=prompt, expected_answer=EXPECTED[prompt], prompt_ids=ids,
                          prefill_scores_sha256=prefill_sha, generated_ids=generated, decoded_response=text,
                          final_answer_text=answer.strip() if think_closed else None,
                          prompt_tokens=len(ids), generated_tokens=len(generated),
                          total_tokens=len(ids) + len(generated), prefill_calls=1,
                          cached_decode_calls=len(generated) - 1, stop_reason=stop,
                          observed_eos_token_id=generated[-1] if stop == 'eos' else None))
        print(f'{name}: {len(generated)} generated tokens, {stop}; final answer {cases[-1]["final_answer_text"]!r}', flush=True)

    pins = json.loads(PINS.read_text())
    return dict(model=pins['model'], revision=pins['revision'], device='cpu', dtype='auto',
                attention='sdpa', cache='dynamic', threads=torch.get_num_threads(),
                schedule='one complete prompt, then one cached token per forward',
                decoding='greedy argmax over valid tokenizer IDs; no sampling',
                context_limit=CONTEXT, valid_vocabulary=VALID_VOCAB, eos_token_id=eos,
                eos_token=tokenizer.eos_token, chat_end_token_id=tokenizer.convert_tokens_to_ids('<|im_end|>'),
                machine=dict(arch=platform.machine(), macos=platform.mac_ver()[0],
                             build=subprocess.check_output(['sw_vers', '-buildVersion'], text=True).strip(),
                             hardware=subprocess.check_output(['sysctl', '-n', 'hw.model'], text=True).strip(),
                             cpu=subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip(),
                             logical_cpus=os.cpu_count(), memory_bytes=int(subprocess.check_output(['sysctl', '-n', 'hw.memsize']))),
                software=dict(python=platform.python_version(), torch=torch.__version__,
                              transformers=version('transformers'), tokenizers=version('tokenizers')),
                inputs_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (Path(__file__), PROMPTS, PINS, score_reference)},
                cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    result = capture(args.snapshot)
    with args.output.open('x') as f:
        f.write(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
