"""The language model, running on this Mac with MLX.

The table description is long and the same for every question about a database,
so we process it once and keep the model's memory of it (the "prompt cache").
"""

import copy
import math

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
from mlx_lm.sample_utils import make_sampler

MODEL = "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"


class LLM:
    def __init__(self, name=MODEL, seed=0):
        # MLX keeps freed memory for later use. Without a limit this grew to 11 GB
        # on a 16 GB Mac, which then started swapping and became 4 times slower.
        mx.set_cache_limit(256 * 1024 * 1024)
        self.model, self.tokenizer = load(name)
        self.stop = [[t] for t in self.tokenizer.eos_token_ids]
        self.yes = [self._one(t) for t in ("Yes", " Yes", "yes")]
        self.no = [self._one(t) for t in ("No", " No", "no")]
        self._prefix = None  # (text, cache)
        mx.random.seed(seed)

    def _one(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)[0]

    def _tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def count(self, text):
        return len(self._tokens(text))

    def _read(self, tokens, cache):
        """Let the model read tokens; return its prediction for the next one."""
        logits = None
        for i in range(0, len(tokens), 512):
            logits = self.model(mx.array(tokens[i:i + 512])[None], cache=cache)[0, -1]
            mx.eval(logits, [c.state for c in cache])
        return logits

    def _cache_for(self, prefix):
        if self._prefix is None or self._prefix[0] != prefix:
            cache = make_prompt_cache(self.model)
            self._read(self._tokens(prefix), cache)
            self._prefix = (prefix, cache)
        return self._prefix[1]

    def _complete(self, tokens, marker):
        """Has the model closed the query of its final answer?"""
        if "`" not in self.tokenizer.decode(tokens[-1:]):
            return False
        answer = self.tokenizer.decode(tokens).partition(marker)[2]
        return answer.count("```") >= 2

    def _after(self, tokens, marker):
        """Where the answer begins, if the model thinks first. Its thoughts do not count for the probabilities."""
        if not marker or marker not in self.tokenizer.decode(tokens):
            return 0
        low, high = 0, len(tokens)
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (low, middle) if marker in self.tokenizer.decode(tokens[:middle]) else (middle, high)
        return high if high < len(tokens) else 0

    def write(self, prefix, rest, samples=0, temperature=0.8, max_tokens=320, marker=None):
        """Return [(text, average log-probability, lowest log-probability)].

        The first answer is the model's single best guess. The others are
        `samples` random tries, used to see how much the model agrees with itself.
        """
        cache = self._cache_for(prefix)
        tokens = self._tokens(rest)
        self._read(tokens[:-1], cache)
        count = samples + 1
        batch = BatchGenerator(self.model, stop_tokens=self.stop, completion_batch_size=count, prefill_batch_size=count)
        try:
            random = make_sampler(temp=temperature, top_p=0.95)
            ids = batch.insert([[tokens[-1]]] * count, [max_tokens] * count,
                               caches=[copy.copy(cache) for _ in range(count)],
                               samplers=[make_sampler(temp=0.0)] + [random] * samples)
            text, logs = {i: [] for i in ids}, {i: [] for i in ids}
            while replies := batch.next_generated():
                for r in replies:
                    if r.finish_reason != "stop":
                        text[r.uid].append(r.token)
                        logs[r.uid].append(r.logprobs[r.token].item())
                    if marker and r.finish_reason is None and self._complete(text[r.uid], marker):
                        batch.remove([r.uid])  # the query is there; the model would only repeat it
        finally:
            batch.close()
            trim_prompt_cache(cache, len(tokens) - 1)
        logs = {i: logs[i][self._after(text[i], marker):] for i in ids}
        return [(self.tokenizer.decode(text[i]), sum(logs[i]) / max(1, len(logs[i])), min(logs[i], default=0.0)) for i in ids]

    def chance_of_yes(self, prefix, rest):
        """Ask a yes/no question and return how strongly the model leans to yes."""
        cache = self._cache_for(prefix)
        tokens = self._tokens(rest)
        logits = self._read(tokens, cache).astype(mx.float32)
        trim_prompt_cache(cache, len(tokens))
        yes, no = (mx.logsumexp(logits[mx.array(t)]).item() for t in (self.yes, self.no))
        return 1 / (1 + math.exp(max(-700, min(700, no - yes))))
