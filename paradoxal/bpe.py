import argparse
import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

PATTERN = re.compile(r" ?[^\W\d_]+| ?\d{1,3}| ?_+| ?[^\s\w]+|\s+(?!\S)|\s+")
SPECIALS = ["<|user|>", "<|bot|>", "<|end|>", "<|doc|>", "<|tool|>", "<|pad|>"]


class BPE:
    def __init__(self, merges, specials=SPECIALS):
        self.merges = [tuple(m) for m in merges]
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.specials = {s: len(self.vocab) + i for i, s in enumerate(specials)}
        self.special_names = {i: s for s, i in self.specials.items()}
        self.size = len(self.vocab) + len(specials)
        self._special_re = re.compile("(" + "|".join(map(re.escape, specials)) + ")")
        self._cache = {}

    def __getitem__(self, name):
        return self.specials[name]

    def _chunk(self, chunk):
        ids = self._cache.get(chunk)
        if ids is not None:
            return ids
        ids = list(chunk.encode())
        while len(ids) > 1:
            rank, pair = min((self.ranks.get(p, len(self.ranks)), p) for p in zip(ids, ids[1:]))
            if rank == len(self.ranks):
                break
            merged, new, j = 256 + rank, [], 0
            while j < len(ids):
                if j + 1 < len(ids) and (ids[j], ids[j + 1]) == pair:
                    new.append(merged)
                    j += 2
                else:
                    new.append(ids[j])
                    j += 1
            ids = new
        if len(self._cache) < 1_000_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text):
        out = []
        for part in self._special_re.split(text):
            if part in self.specials:
                out.append(self.specials[part])
            elif part:
                for chunk in PATTERN.findall(part):
                    out.extend(self._chunk(chunk))
        return out

    def decode(self, ids):
        data = b"".join(self.vocab[i] if i < len(self.vocab) else self.special_names[i].encode() for i in ids)
        return data.decode("utf-8", errors="replace")

    def save(self, path):
        Path(path).write_text(json.dumps({"merges": self.merges, "specials": list(self.specials)}))

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        return cls(data["merges"], data["specials"])


def train(texts, size, log_every=1000):
    counts = Counter()
    for text in texts:
        counts.update(PATTERN.findall(text))
    counts = {w: c for w, c in counts.items() if c >= 2}
    words = [list(w.encode()) for w in counts]
    freqs = list(counts.values())
    del counts
    pair_count, where = defaultdict(int), defaultdict(set)
    for wi, w in enumerate(words):
        for p in zip(w, w[1:]):
            pair_count[p] += freqs[wi]
            where[p].add(wi)
    heap = [(-c, p) for p, c in pair_count.items()]
    heapq.heapify(heap)
    merges, wanted = [], size - 256 - len(SPECIALS)
    print(f"{len(words):,} mots distincts, {len(pair_count):,} paires", flush=True)
    while len(merges) < wanted and heap:
        c, pair = heapq.heappop(heap)
        if pair_count.get(pair, 0) != -c:
            continue
        if -c < 2:
            break
        new_id = 256 + len(merges)
        merges.append(pair)
        changed = set()
        for wi in where.pop(pair):
            w, f = words[wi], freqs[wi]
            if len(w) < 2:
                continue
            for q in zip(w, w[1:]):
                pair_count[q] -= f
                changed.add(q)
            nw, j = [], 0
            while j < len(w):
                if j + 1 < len(w) and w[j] == pair[0] and w[j + 1] == pair[1]:
                    nw.append(new_id)
                    j += 2
                else:
                    nw.append(w[j])
                    j += 1
            words[wi] = nw
            for q in zip(nw, nw[1:]):
                pair_count[q] += f
                where[q].add(wi)
                changed.add(q)
        pair_count.pop(pair, None)
        for q in changed:
            if pair_count.get(q, 0) > 0:
                heapq.heappush(heap, (-pair_count[q], q))
        if len(merges) % log_every == 0:
            print(f"{len(merges):,}/{wanted:,} fusions", flush=True)
    return BPE(merges)


def sample_texts(megabytes):
    import pyarrow.parquet as pq
    files = sorted(Path("data/wiki").glob("frwiki-*.parquet"))
    budget = megabytes * 1_000_000 // len(files)
    for path in files:
        taken = 0
        for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=2000):
            for text in batch.column(0).to_pylist():
                yield text
                taken += len(text)
            if taken > budget:
                break
    for path in Path("teacher/donnees").glob("*.jsonl"):
        yield path.read_text()
    import random
    from paradoxal.chat_data import sample_dialogue_v5
    rng = random.Random(0)
    for _ in range(50_000):
        q, a = sample_dialogue_v5(rng)
        yield f"<|user|>{q}<|bot|>{a}<|end|>"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--taille", type=int, default=16384)
    p.add_argument("--mo", type=int, default=250, help="mégaoctets de Wikipédia pour apprendre les fusions")
    p.add_argument("--sortie", default="modeles/tokenizer-16k.json")
    args = p.parse_args()
    bpe = train(sample_texts(args.mo), args.taille)
    bpe.save(args.sortie)
    test = "Bonjour ! PARADOXAL Vertigo réfléchit en boucle : 347 × 29 = 10063. [outil:meteo|Toulouse]"
    ids = bpe.encode(test)
    assert bpe.decode(ids) == test
    print(f"{args.sortie} : {bpe.size} jetons. « {test} » -> {len(ids)} jetons au lieu de {len(test.encode())} octets.")


if __name__ == "__main__":
    main()
