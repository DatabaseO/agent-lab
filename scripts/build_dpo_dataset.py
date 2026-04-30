import argparse, json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='data/datasets/sft_sample.jsonl')
    parser.add_argument('--out', default='data/datasets/dpo_pairs.jsonl')
    parser.add_argument('--dry-run', action='store_true', default=False)
    args = parser.parse_args()
    n = 0
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with Path(args.input).open('r', encoding='utf-8') as f, out.open('w', encoding='utf-8') as writer:
        for line in f:
            ex = json.loads(line); msgs = ex.get('messages', [])
            if len(msgs) >= 3:
                writer.write(json.dumps({'prompt':msgs[1]['content'], 'chosen':msgs[2]['content'], 'rejected':'TODO: 需要人工或评测模型生成较差答案后再用于 DPO。'}, ensure_ascii=False) + '\n')
                n += 1
    print(f'Wrote {n} pairs to {args.out}')
if __name__ == '__main__': main()
