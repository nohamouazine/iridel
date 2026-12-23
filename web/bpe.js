// Le tokenizer d'Iridel (BPE sur les octets), même règles que paradoxal/bpe.py.

const MOTIF = / ?[^\P{L}]+| ?\p{Nd}{1,3}| ?_+| ?[^\s\p{L}\p{Nd}_]+|\s+(?!\S)|\s+/gu;

export class BPE {
  constructor({ merges, specials }) {
    this.vocab = [];
    for (let i = 0; i < 256; i++) this.vocab.push(Uint8Array.of(i));
    this.rangs = new Map();
    merges.forEach(([a, b], i) => {
      const x = this.vocab[a], y = this.vocab[b], z = new Uint8Array(x.length + y.length);
      z.set(x); z.set(y, x.length);
      this.vocab.push(z);
      this.rangs.set(a * 65536 + b, i);
    });
    this.specials = {};
    specials.forEach((s, i) => (this.specials[s] = this.vocab.length + i));
    this.noms = Object.fromEntries(Object.entries(this.specials).map(([k, v]) => [v, k]));
  }

  morceau(txt) {
    let ids = [...new TextEncoder().encode(txt)];
    while (ids.length > 1) {
      let best = Infinity, at = -1;
      for (let j = 0; j + 1 < ids.length; j++) {
        const r = this.rangs.get(ids[j] * 65536 + ids[j + 1]);
        if (r !== undefined && r < best) { best = r; at = j; }
      }
      if (at < 0) break;
      const a = ids[at], b = ids[at + 1], out = [];
      for (let j = 0; j < ids.length; j++) {
        if (j + 1 < ids.length && ids[j] === a && ids[j + 1] === b) { out.push(256 + best); j++; }
        else out.push(ids[j]);
      }
      ids = out;
    }
    return ids;
  }

  encode(txt) {
    const out = [];
    for (const m of txt.match(MOTIF) || []) out.push(...this.morceau(m));
    return out;
  }

  decode(ids) {
    const parts = ids.map((i) => this.vocab[i] ?? new TextEncoder().encode(this.noms[i] || ""));
    const n = parts.reduce((a, p) => a + p.length, 0), b = new Uint8Array(n);
    let o = 0;
    for (const p of parts) { b.set(p, o); o += p.length; }
    return new TextDecoder().decode(b);
  }
}
