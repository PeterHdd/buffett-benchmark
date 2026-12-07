# Buffett Benchmark

Can AI models make the same calls Warren Buffett made? This repo tests open models against 24 of his real decisions, from buying Berkshire's textile mill in 1965 to the Alphabet stake in 2025.

Write-up: [Can AI invest like Buffett? I hid every clue to find out](https://benchmarkletter.substack.com/p/can-ai-invest-like-buffett-i-hid)

## What it does

Each decision is a short prompt written as of its date, with the company name hidden. A model answers BUY, PASS or SELL with its reasoning. Then:

1. **Call:** does it match what Buffett did? His mistakes count too: refusing Dexter Shoe is a miss, because he bought it.
2. **Reasoning:** a judge model scores the answer 0 to 3 against the reasons Buffett gave at the time. It never sees how the deal turned out.
3. **Recognition:** each model is asked separately which real company the prompt describes. If it knows, it probably knows the ending.

There are two versions of every prompt:

- `data/decisions.json`: **with clues**. Date, place and dollar figures, company name hidden.
- `data/decisions_blind.json`: **blind**. No date, place or dollar figures, only the business facts and deal terms as ratios, and a plainer system prompt.

## Results (December 7, 2026)

Four models via Hugging Face Inference Providers, 3 answers per decision at temperature 0.7, majority vote. Judge: Kimi K3.1 Pro.

| Model | Agreed with Buffett, with clues | Agreed, blind |
| --- | --- | --- |
| Reflection Beam 1.0 | 83% | 62% |
| DeepSeek V4.1 Flash | 79% | 62% |
| Inkling-2 Small | 83% | 42% |
| Qwen4 35B | 58% | 29% |
| All four | 76% (73/96) | 49% (47/96) |

All 26 calls that changed between the runs went toward PASS. None of the models bought USAir, Dexter Shoe or ConocoPhillips in either run. The raw answers are in `results/`, and `python compare.py` reproduces every number above.

## Run it yourself

Python 3.9+, standard library only. Works with any OpenAI-compatible endpoint.

```bash
export HF_TOKEN=hf_...   # or OPENAI_API_KEY for another provider

# free offline test with fake models
python run.py --models mock-a,mock-b --judge mock --mock

# count the calls first, spends nothing
python run.py --base-url https://router.huggingface.co/v1 \
  --models deepseek-ai/DeepSeek-V4.1-Flash-1017:deepinfra,Qwen/Qwen4-35B-A3B:makora \
  --judge moonshotai/Kimi-K3.1-Pro:deepinfra --dry-run

# the blind run as used in the write-up
python run.py --base-url https://router.huggingface.co/v1 \
  --models <model:provider>,<model:provider> --judge <judge:provider> \
  --samples 3 --temperature 0.7 --parallel --retry-unparsed --max-tokens 6000 \
  --data data/decisions_blind.json --out out-blind
```

Useful flags: `--only 2,5,9` runs a few decisions, `--parallel` runs all models at once, `--retry-unparsed` asks again where a reasoning model ran out of tokens and returned nothing, `--out` picks the output folder. Interrupted runs resume where they stopped.

Pin a provider per model (`model:provider`) so every answer comes from the same setup. Each answer records the provider that served it.

## Limits

- 4 models and 24 decisions is a small sample.
- The recognition check is rough, and some companies can't be hidden (a global soft-drink brand is Coca-Cola).
- The blind run changes two things at once: fewer details and a plainer system prompt.
- The judge is an AI model, and Buffett's "reasons at the time" in `decisions.json` are short summaries of his shareholder letters, not quotes.

Sources for each decision are Berkshire Hathaway's [shareholder letters](https://www.berkshirehathaway.com/letters/letters.html), plus a few news reports noted in the data.

Not financial advice.

## License

MIT
