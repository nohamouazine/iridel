"""Iridel pour le navigateur : poids en int8 (une échelle par ligne) + un petit en-tête JSON."""
import json, struct, sys
import numpy as np
import torch

src, dst = sys.argv[1], sys.argv[2]
s = torch.load(src, map_location="cpu")
m = {k: v.float() for k, v in s["model"].items()}
from iridel import TAILLES
cfg = dict(TAILLES[s["taille"]])

tetes, morceaux, pos = [], [], 0
for k, v in m.items():
    a = v.numpy()
    if a.ndim >= 2 and k != "pos":
        a = a.reshape(a.shape[0], -1)
        ech = np.abs(a).max(1) / 127 + 1e-12
        q = np.clip(np.round(a / ech[:, None]), -127, 127).astype(np.int8)
        tetes.append(dict(nom=k, forme=list(a.shape), type="i8", ech=pos, val=pos + a.shape[0] * 4))
        morceaux += [ech.astype(np.float32).tobytes(), q.tobytes()]
        pos += a.shape[0] * 4 + q.size
    else:
        b = a.astype(np.float32).tobytes()
        tetes.append(dict(nom=k, forme=list(a.shape), type="f32", val=pos))
        morceaux.append(b); pos += len(b)
    pad = (-pos) % 4
    if pad:
        morceaux.append(b"\0" * pad); pos += pad
tete = json.dumps(dict(config=cfg, version=s.get("version"), tenseurs=tetes)).encode()
tete += b" " * ((-len(tete)) % 4)
with open(dst, "wb") as f:
    f.write(b"IRDL" + struct.pack("<I", len(tete)) + tete)
    for b in morceaux:
        f.write(b)
print(dst, round((8 + len(tete) + pos) / 1e6, 1), "Mo")
