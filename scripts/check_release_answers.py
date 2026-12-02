"""Run the Swift CLI to EOS and compare token IDs, streamed text and stop reason."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cli', type=Path)
    p.add_argument('model', type=Path)
    p.add_argument('output', type=Path, help='new directory; one raw native result per prompt')
    p.add_argument('--cases', nargs='+', choices=('prompt0','prompt1','prompt2'), default=['prompt0','prompt1','prompt2'])
    args = p.parse_args()
    fixture = Path(__file__).resolve().parents[1] / 'evidence/09-generation-reference/greedy-primary.json'
    ref = json.loads(fixture.read_text())
    missing = set(args.cases) - {case['case'] for case in ref['cases']}
    if missing:
        p.error('Missing requested reference cases: ' + ', '.join(sorted(missing)))
    args.output.mkdir(exist_ok=False)
    rows = []
    for case in ref['cases']:
        name = case['case']
        if name not in args.cases:
            continue
        result = subprocess.check_output([args.cli.resolve(), '--json', args.model, case['prompt']])
        (args.output/(name+'.json')).write_bytes(result)
        native = json.loads(result)
        generation = native['generation']
        tokens, gold = generation['generatedIDs'], case['generated_ids']
        first = next((i for i,(a,b) in enumerate(zip(tokens,gold)) if a != b), min(len(tokens),len(gold)))
        text_match = native['text'] == case['decoded_response'].removesuffix(ref['eos_token'])
        ok = generation['promptTokens'] == case['prompt_tokens'] and tokens == gold and text_match and generation['stop'] == 'eos'
        rows.append(dict(case=name, passed=ok, matching_prefix=first, generated=len(tokens), expected=len(gold),
                         stop=generation['stop'], text_exact=text_match, final_answer=native['text'].rpartition('</think>')[-1].strip(),
                         load_seconds=native['loadSeconds'], generation_seconds=native['generationSeconds'],
                         first_text_seconds=native.get('firstTextSeconds')))
        print(name, 'pass' if ok else 'FAIL', generation['stop'], len(tokens), flush=True)
    passed = all(r['passed'] for r in rows)
    (args.output/'results.json').write_text(json.dumps(dict(reference_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
                                                           passed=passed, rows=rows), indent=2, allow_nan=False)+'\n')
    raise SystemExit(0 if passed else 1)
