import io, json, math, re, socket, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import torch
from PIL import Image, ImageOps

from iridel import IMG, TAILLES, RACINE, Iridel, encoder
from paradoxal.bpe import BPE

bpe = BPE.load(RACINE / "modeles/tokenizer-16k.json")
s = torch.load(sys.argv[1] if len(sys.argv) > 1 else RACINE / "iridel-5.pt", map_location="cpu")
model = Iridel(bpe.size, **TAILLES[s["taille"]])
model.load_state_dict(s["model"])
model.eval()
torch.set_num_threads(2)

PAGE = """<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<title>Iridel</title>
<style>body{font:18px system-ui;background:#000;color:#eee;margin:24px;max-width:480px}
label,button{display:block;width:100%;cursor:pointer;border:1px solid #555;background:#000;color:#eee;font:inherit;
padding:18px;text-align:center;border-radius:10px;margin-top:12px}
#c{position:relative;margin-top:16px}img{width:100%;border-radius:10px;display:block}
.p{position:absolute;transform:translate(-50%,-50%);background:#fff;color:#000;font-size:13px;padding:2px 6px;border-radius:6px}
p{font-size:22px;white-space:pre-line}input[type=text]{width:100%;box-sizing:border-box;font:inherit;padding:14px;
border-radius:10px;border:1px solid #555;background:#111;color:#eee;margin-top:12px}</style>
<h1>Iridel</h1>
<label>Prendre une photo<input id=f type=file accept=image/* capture=environment hidden></label>
<label>Importer une image<input id=g type=file accept=image/* hidden></label>
<div id=c><img id=i></div><p id=r></p>
<div id=q hidden><input id=m type=text placeholder="un objet en anglais : dog, cup, shoe..."><button id=b>Y en a-t-il un ?</button><p id=rq></p></div>
<script>
let photo=null;
f.onchange=g.onchange=async e=>{photo=e.target.files[0];if(!photo)return;i.src=URL.createObjectURL(photo);
document.querySelectorAll('.p').forEach(x=>x.remove());r.textContent='...';rq.textContent='';
const d=await (await fetch('/',{method:'POST',body:photo})).json();
r.textContent=d.texte+(d.objets?'\\n\\nObjets : '+d.objets:'');
for(const [n,x,y] of d.places){const s=document.createElement('span');s.className='p';s.textContent=n;
s.style.left=(x*10+5)+'%';s.style.top=(y*10+5)+'%';c.appendChild(s)}
q.hidden=!d.questions}
b.onclick=async()=>{if(!photo||!m.value.trim())return;rq.textContent='...';
rq.textContent=await (await fetch('/question?objet='+encodeURIComponent(m.value.trim()),{method:'POST',body:photo})).text()}
</script>"""

VERSION = s.get("version", 1)


def generer(x, debut):
    fin = bpe["<|end|>"]
    r = model.decrire(x, bpe[debut], fin)[0].tolist()
    return bpe.decode(r[:r.index(fin)] if fin in r else r).strip()


def image(octets):
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(octets))).convert("RGB")
    im.draft("RGB", (IMG * 2, IMG * 2))
    a = np.asarray(im.resize((IMG, IMG), Image.BICUBIC), dtype=np.uint8)
    return torch.from_numpy(a).permute(2, 0, 1)[None].float() / 127.5 - 1


def decrire(octets):
    x = image(octets)
    d = {"texte": generer(x, "<|doc|>"), "objets": "", "places": [], "questions": VERSION >= 3}
    if VERSION >= 2:
        d["objets"] = generer(x, "<|user|>")
    if VERSION >= 3:
        for item in generer(x, "<|tool|>").split(","):
            m = re.match(r"\s*(.+?)\s+(\d)\s+(\d)\s*$", item)
            if m:
                d["places"].append([m.group(1), int(m.group(2)), int(m.group(3))])
    return json.dumps(d)


@torch.no_grad()
def oui_non(octets, objet):
    x = image(octets)
    pad = bpe["<|pad|>"]
    score = {}
    for rep in ("yes", "no"):
        ids = torch.tensor([encoder(bpe, f"is there a {objet.lower()}? {rep}", "<|bot|>")])
        lp = torch.log_softmax(model(x, ids[:, :-1]).float(), -1).gather(-1, ids[:, 1:, None])[..., 0]
        score[rep] = (lp * (ids[:, 1:] != pad)).sum().item()
    p = 1 / (1 + math.exp(score["no"] - score["yes"]))
    return f"{'Oui' if p > 0.5 else 'Non'} ({round(100 * max(p, 1 - p))} % sûr)"


class Page(BaseHTTPRequestHandler):
    def envoyer(self, texte, type_="text/html"):
        b = texte.encode()
        self.send_response(200)
        self.send_header("Content-Type", type_ + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self.envoyer(PAGE)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if n > 30_000_000:
            return self.envoyer("photo trop lourde", "text/plain")
        try:
            octets = self.rfile.read(n)
            if self.path.startswith("/question"):
                from urllib.parse import parse_qs, urlparse
                objet = parse_qs(urlparse(self.path).query).get("objet", [""])[0][:40]
                return self.envoyer(oui_non(octets, objet), "text/plain")
            self.envoyer(decrire(octets), "application/json")
        except Exception as e:
            self.envoyer(f"erreur : {e}", "text/plain")

    def log_message(self, *a):
        pass


so = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
so.connect(("10.255.255.255", 1))
ip = so.getsockname()[0]
print(f"Sur le téléphone (même wifi) : http://{ip}:8000   (Ctrl+C pour arrêter)", flush=True)
HTTPServer(("0.0.0.0", 8000), Page).serve_forever()
