// Iridel dans le navigateur : lecture des poids int8 et passage avant, sans librairie.

export const IMG = 160, PATCH = 16, NP = (IMG / PATCH) ** 2, TXT = 40;

export class Iridel {
  constructor(buffer) {
    const dv = new DataView(buffer);
    const n = dv.getUint32(4, true);
    const tete = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, n)));
    const base = 8 + n;
    this.cfg = tete.config;
    this.version = tete.version;
    this.t = {};
    for (const x of tete.tenseurs) {
      if (x.type === "f32") {
        const len = x.forme.reduce((a, b) => a * b, 1);
        this.t[x.nom] = { f: new Float32Array(buffer, base + x.val, len), forme: x.forme };
      } else {
        const [r, c] = x.forme;
        this.t[x.nom] = { ech: new Float32Array(buffer, base + x.ech, r), q: new Int8Array(buffer, base + x.val, r * c), r, c };
      }
    }
    const { d, heads } = this.cfg;
    this.d = d; this.h = heads; this.hd = d / heads;
    this.hid = this.t["vision.0.down.weight"]?.c ?? this.t["fusion.0.down.weight"].c;
    this.vocab = this.t["tok.weight"].r;
    const half = this.hd / 2, T = NP + TXT;
    this.cos = new Float32Array(T * half); this.sin = new Float32Array(T * half);
    for (let p = 0; p < T; p++)
      for (let i = 0; i < half; i++) {
        const a = p / Math.pow(10000, (2 * i) / this.hd);
        this.cos[p * half + i] = Math.cos(a); this.sin[p * half + i] = Math.sin(a);
      }
    this.ligne = new Float32Array(Math.max(this.hid, d * 3, 768));
  }

  // y[t][o] = sum_i x[t][i] * W[o][i] (W en int8, une échelle par ligne)
  lineaire(x, T, nom, biais) {
    const W = this.t[nom], { r, c, q, ech } = W, y = new Float32Array(T * r), w = this.ligne;
    const b = biais ? this.t[biais].f : null;
    for (let o = 0; o < r; o++) {
      const off = o * c;
      for (let i = 0; i < c; i++) w[i] = q[off + i];
      const s = ech[o], bo = b ? b[o] : 0;
      for (let t = 0; t < T; t++) {
        const xo = t * c;
        let a0 = 0, a1 = 0, a2 = 0, a3 = 0, i = 0;
        for (; i + 3 < c; i += 4) {
          a0 += x[xo + i] * w[i]; a1 += x[xo + i + 1] * w[i + 1];
          a2 += x[xo + i + 2] * w[i + 2]; a3 += x[xo + i + 3] * w[i + 3];
        }
        for (; i < c; i++) a0 += x[xo + i] * w[i];
        y[t * r + o] = (a0 + a1 + a2 + a3) * s + bo;
      }
    }
    return y;
  }

  norme(x, T, dim, poids, out = new Float32Array(T * dim)) {
    for (let t = 0; t < T; t++) {
      const o = t * dim;
      let s = 0;
      for (let i = 0; i < dim; i++) s += x[o + i] * x[o + i];
      const k = 1 / Math.sqrt(s / dim + 1e-6);
      for (let i = 0; i < dim; i++) out[o + i] = x[o + i] * k * poids[i];
    }
    return out;
  }

  // un bloc ; cache = {k, v, n} pour la fusion (positions déjà vues), null pour la vision
  bloc(x, T, nom, cache, pos0) {
    const { d, h, hd } = this, half = hd / 2;
    const n1 = this.norme(x, T, d, this.t[nom + ".n1.weight"].f);
    const qkv = this.lineaire(n1, T, nom + ".qkv.weight");
    const qw = this.t[nom + ".qn.weight"].f, kw = this.t[nom + ".kn.weight"].f;
    const q = new Float32Array(T * d), k = new Float32Array(T * d), v = new Float32Array(T * d);
    for (let t = 0; t < T; t++)
      for (let j = 0; j < h; j++) {
        const src = t * 3 * d + j * hd, dst = t * d + j * hd;
        for (const [arr, off, w] of [[q, 0, qw], [k, d, kw]]) {
          let s = 0;
          for (let i = 0; i < hd; i++) s += qkv[src + off + i] ** 2;
          const f = 1 / Math.sqrt(s / hd + 1e-6);
          for (let i = 0; i < hd; i++) arr[dst + i] = qkv[src + off + i] * f * w[i];
          if (cache) {
            const p = (pos0 + t) * half;
            for (let i = 0; i < half; i++) {
              const a = arr[dst + 2 * i], b = arr[dst + 2 * i + 1], c = this.cos[p + i], sn = this.sin[p + i];
              arr[dst + 2 * i] = a * c - b * sn; arr[dst + 2 * i + 1] = a * sn + b * c;
            }
          }
        }
        for (let i = 0; i < hd; i++) v[dst + i] = qkv[src + 2 * d + i];
      }
    let K = k, V = v, S = T, avant = 0;
    if (cache) {
      avant = cache.n;
      cache.k.set(k, avant * d); cache.v.set(v, avant * d); cache.n += T;
      K = cache.k; V = cache.v; S = cache.n;
    }
    const a = new Float32Array(T * d), sc = new Float32Array(S), echelle = 1 / Math.sqrt(hd);
    for (let t = 0; t < T; t++) {
      // vision et image : tout voir ; texte : l'image et les mots d'avant
      const lim = cache ? (pos0 + t < NP ? Math.min(NP, S) : avant + t + 1) : S;
      for (let j = 0; j < h; j++) {
        const qo = t * d + j * hd;
        let m = -Infinity;
        for (let s = 0; s < lim; s++) {
          const ko = s * d + j * hd;
          let z = 0;
          for (let i = 0; i < hd; i++) z += q[qo + i] * K[ko + i];
          sc[s] = z * echelle;
          if (sc[s] > m) m = sc[s];
        }
        let tot = 0;
        for (let s = 0; s < lim; s++) { sc[s] = Math.exp(sc[s] - m); tot += sc[s]; }
        for (let s = 0; s < lim; s++) {
          const p = sc[s] / tot, vo = s * d + j * hd;
          for (let i = 0; i < hd; i++) a[qo + i] += p * V[vo + i];
        }
      }
    }
    const o = this.lineaire(a, T, nom + ".out.weight");
    for (let i = 0; i < T * d; i++) x[i] += o[i];
    const n2 = this.norme(x, T, d, this.t[nom + ".n2.weight"].f);
    const gu = this.lineaire(n2, T, nom + ".gu.weight"), hid = this.hid;
    const m = new Float32Array(T * hid);
    for (let t = 0; t < T; t++)
      for (let i = 0; i < hid; i++) {
        const g = gu[t * 2 * hid + i], u = gu[t * 2 * hid + hid + i];
        m[t * hid + i] = (g / (1 + Math.exp(-g))) * u;
      }
    const dn = this.lineaire(m, T, nom + ".down.weight");
    for (let i = 0; i < T * d; i++) x[i] += dn[i];
    return x;
  }

  // pixels : Uint8Array 160*160*3 (RGB) -> caches de la fusion, prêts pour le texte
  voir(pixels) {
    const { d } = this, p = new Float32Array(NP * 768);
    for (let py = 0; py < 10; py++)
      for (let px = 0; px < 10; px++) {
        const o = (py * 10 + px) * 768;
        for (let c = 0; c < 3; c++)
          for (let ky = 0; ky < 16; ky++)
            for (let kx = 0; kx < 16; kx++)
              p[o + c * 256 + ky * 16 + kx] = pixels[((py * 16 + ky) * IMG + px * 16 + kx) * 3 + c] / 127.5 - 1;
      }
    let x = this.lineaire(p, NP, "patch.weight", "patch.bias");
    const pos = this.t.pos.f;
    for (let i = 0; i < NP * d; i++) x[i] += pos[i];
    for (let l = 0; l < this.cfg.vision; l++) x = this.bloc(x, NP, `vision.${l}`, null, 0);
    const caches = [];
    for (let l = 0; l < this.cfg.fusion; l++) {
      const c = { k: new Float32Array((NP + TXT) * d), v: new Float32Array((NP + TXT) * d), n: 0 };
      x = this.bloc(x, NP, `fusion.${l}`, c, 0);
      caches.push(c);
    }
    return caches;
  }

  copie(caches) {
    return caches.map((c) => ({ k: c.k.slice(), v: c.v.slice(), n: c.n }));
  }

  // les mots ids (après l'image) ; renvoie les log-probas du dernier, ou de tous si tous=true
  mots(caches, ids, tous = false) {
    const { d } = this, T = ids.length, E = this.t["tok.weight"];
    let x = new Float32Array(T * d);
    for (let t = 0; t < T; t++) {
      const o = ids[t] * d, s = E.ech[ids[t]];
      for (let i = 0; i < d; i++) x[t * d + i] = E.q[o + i] * s;
    }
    const pos0 = caches[0].n;
    for (let l = 0; l < this.cfg.fusion; l++) x = this.bloc(x, T, `fusion.${l}`, caches[l], pos0);
    const from = tous ? 0 : T - 1, n = T - from;
    const h = this.norme(x.subarray(from * d), n, d, this.t["norm.weight"].f);
    return this.lineaire(h, n, "tok.weight");
  }

  decrire(caches, debut, fin, n = 30) {
    const c = this.copie(caches), sortie = [];
    let id = debut;
    for (let s = 0; s < n; s++) {
      const z = this.mots(c, [id]);
      let best = 0;
      for (let i = 1; i < z.length; i++) if (z[i] > z[best]) best = i;
      if (best === fin) break;
      sortie.push(best); id = best;
    }
    return sortie;
  }

  // somme des log-probas des mots ids[1:] sachant ids[:-1]
  score(caches, ids) {
    const c = this.copie(caches), z = this.mots(c, ids.slice(0, -1), true), V = this.vocab;
    let tot = 0;
    for (let t = 0; t < ids.length - 1; t++) {
      const row = z.subarray(t * V, (t + 1) * V);
      let m = -Infinity;
      for (let i = 0; i < V; i++) if (row[i] > m) m = row[i];
      let s = 0;
      for (let i = 0; i < V; i++) s += Math.exp(row[i] - m);
      tot += row[ids[t + 1]] - m - Math.log(s);
    }
    return tot;
  }
}
