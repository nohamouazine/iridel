import argparse, csv, json, math, os, pathlib, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RACINE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from paradoxal.bpe import BPE
from paradoxal.vertigo2 import RMSNorm, rope_tables, rotate

TAILLES = {"micro": dict(d=512, heads=8, vision=4, fusion=8),
           "base": dict(d=640, heads=10, vision=8, fusion=8),
           "test": dict(d=64, heads=4, vision=1, fusion=1)}
IMG, PATCH, TXT = 160, 16, 40


class Bloc(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qn, self.kn = RMSNorm(self.hd), RMSNorm(self.hd)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        hid = 64 * math.ceil(8 * d / 3 / 64)
        self.gu = nn.Linear(d, 2 * hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)
        self.dp = 0.0

    def chemin(self, y):
        if self.training and self.dp > 0:
            garde = (torch.rand(y.shape[0], 1, 1, device=y.device) >= self.dp).to(y.dtype)
            return y * garde / (1 - self.dp)
        return y

    def forward(self, x, masque=None, cos=None, sin=None):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = self.qn(q), self.kn(k)
        if cos is not None:
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        a = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v, attn_mask=masque)
        x = x + self.chemin(self.out(a.transpose(1, 2).reshape(b, t, d)))
        g, u = self.gu(self.n2(x)).chunk(2, -1)
        return x + self.chemin(self.down(F.silu(g) * u))


class Iridel(nn.Module):
    def __init__(self, vocab, d, heads, vision, fusion):
        super().__init__()
        self.np = (IMG // PATCH) ** 2
        self.patch = nn.Conv2d(3, d, PATCH, PATCH)
        self.pos = nn.Parameter(torch.randn(1, self.np, d) * 0.02)
        self.vision = nn.ModuleList(Bloc(d, heads) for _ in range(vision))
        self.tok = nn.Embedding(vocab, d)
        self.fusion = nn.ModuleList(Bloc(d, heads) for _ in range(fusion))
        self.norm = RMSNorm(d)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        n = len(self.vision) + len(self.fusion)
        for b in list(self.vision) + list(self.fusion):
            nn.init.normal_(b.out.weight, std=0.02 / math.sqrt(2 * n))
            nn.init.normal_(b.down.weight, std=0.02 / math.sqrt(2 * n))
        T = self.np + TXT
        m = torch.ones(T, T, dtype=torch.bool).tril()
        m[:self.np, :self.np] = True
        self.register_buffer("masque", m, persistent=False)
        cos, sin = rope_tables(T, d // heads, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, img, ids):
        x = self.patch(img).flatten(2).transpose(1, 2) + self.pos
        for b in self.vision:
            x = b(x)
        T = self.np + ids.shape[1]
        h = torch.cat([x, self.tok(ids)], 1)
        for b in self.fusion:
            h = b(h, self.masque[:T, :T], self.cos[:T], self.sin[:T])
        return self.norm(h[:, self.np:]) @ self.tok.weight.T

    @torch.no_grad()
    def decrire(self, img, debut, fin, n=30):
        ids = torch.full((img.shape[0], 1), debut, device=img.device)
        for _ in range(n):
            nxt = self(img, ids)[:, -1].float().argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], 1)
            if (ids == fin).any(1).all():
                break
        return ids[:, 1:]


def indexer(racine):
    fichiers, dossiers = {}, {}
    for d, _, fs in os.walk(racine, followlinks=True):
        jpg = False
        for x in fs:
            if x.endswith(".jpg"):
                jpg = True
            else:
                fichiers.setdefault(x, os.path.join(d, x))
        if jpg:
            dossiers.setdefault(os.path.basename(d), d)
    return fichiers, dossiers


def charger(chemin):
    from PIL import Image
    try:
        im = Image.open(chemin)
        im.draft("RGB", (IMG * 2, IMG * 2))
        return np.asarray(im.convert("RGB").resize((IMG, IMG), Image.BICUBIC), dtype=np.uint8)
    except Exception:
        return np.zeros((IMG, IMG, 3), np.uint8)


def cache_images(chemins, nom, cache):
    fichier = pathlib.Path(cache) / f"{nom}-{IMG}.u8"
    if not fichier.exists() or fichier.stat().st_size < len(chemins) * IMG * IMG * 3:
        t0 = time.time()
        mm = np.lib.format.open_memmap(str(fichier) + ".tmp.npy", "w+", np.uint8, (len(chemins), IMG, IMG, 3))
        with Pool(os.cpu_count()) as p:
            for i, a in enumerate(p.imap(charger, chemins, chunksize=64)):
                mm[i] = a
                if i % 20000 == 0:
                    print(f"  {nom} : {i}/{len(chemins)} images ({time.time()-t0:.0f} s)", flush=True)
        mm.flush(); del mm
        os.replace(str(fichier) + ".tmp.npy", fichier)
    return np.load(fichier, mmap_mode="r")


def encoder(bpe, texte, debut="<|doc|>"):
    ids = [bpe[debut]] + bpe.encode(texte.strip().rstrip(".").lower())[:TXT - 2] + [bpe["<|end|>"]]
    return ids + [bpe["<|pad|>"]] * (TXT - len(ids))


def liste(objets, n=8):
    vus = []
    for _, x, _, _ in sorted(objets, key=lambda o: -o[0]):
        x = x.strip().lower()
        if x and x not in vus:
            vus.append(x)
    return ", ".join(vus[:n])


def places(objets, n=6):
    vus, r = set(), []
    for _, x, cx, cy in sorted(objets, key=lambda o: -o[0]):
        x = x.strip().lower()
        if x and x not in vus:
            vus.add(x)
            r.append(f"{x} {min(9, max(0, int(cx * 10)))} {min(9, max(0, int(cy * 10)))}")
    return ", ".join(r[:n])


LR = re.compile(r"\b(left|right)\b")


def coco(F_, D_, split):
    ann = json.load(open(F_[f"captions_{split}2017.json"]))
    infos = sorted(ann["images"], key=lambda i: i["id"])
    ids = [i["id"] for i in infos]
    chemins = [os.path.join(D_[f"{split}2017"], i["file_name"]) for i in infos]
    taille = {i["id"]: (i["width"], i["height"]) for i in infos}
    leg = {}
    for a in ann["annotations"]:
        leg.setdefault(a["image_id"], []).append(a["caption"].strip())
    inst = json.load(open(F_[f"instances_{split}2017.json"]))
    noms = {c["id"]: c["name"] for c in inst["categories"]}
    obj = {}
    for a in inst["annotations"]:
        w, h = taille[a["image_id"]]
        x, y, bw, bh = a["bbox"]
        obj.setdefault(a["image_id"], []).append((a["area"], noms[a["category_id"]], (x + bw / 2) / w, (y + bh / 2) / h))
    return ids, chemins, leg, obj, sorted(noms.values())


def flickr(F_, D_):
    if "results.csv" not in F_ or "flickr30k_images" not in D_:
        print("Flickr30k absent", flush=True)
        return [], []
    leg = {}
    with open(F_["results.csv"], encoding="utf-8", errors="ignore") as f:
        next(f)
        for ligne in f:
            p = ligne.rstrip("\n").split("|")
            if len(p) == 3 and p[2].strip():
                leg.setdefault(p[0].strip(), []).append(p[2].strip())
    noms = sorted(leg)
    return [os.path.join(D_["flickr30k_images"], n) for n in noms], [leg[n] for n in noms]


def genome(F_, D_):
    if "objects.json" not in F_ or "image_data.json" not in F_:
        print("Visual Genome absent", flush=True)
        return [], []
    hors_coco = {}
    for im in json.load(open(F_["image_data.json"])):
        if im.get("coco_id") is None:
            d, n = im["url"].split("/")[-2:]
            if d in D_:
                hors_coco[im["image_id"]] = (os.path.join(D_[d], n), im["width"], im["height"])
    chemins, objets = [], []
    for im in json.load(open(F_["objects.json"])):
        if im["image_id"] in hors_coco and im["objects"]:
            ch, w, h = hors_coco[im["image_id"]]
            o = [(x.get("w", 0) * x.get("h", 0), x["names"][0], (x["x"] + x["w"] / 2) / w, (x["y"] + x["h"] / 2) / h)
                 for x in im["objects"] if x.get("names") and "x" in x and "w" in x]
            if o:
                chemins.append(ch); objets.append(o)
    return chemins, objets


def questions_coco(obj, categories):
    idx = {c: k for k, c in enumerate(categories)}
    co = np.zeros((len(categories), len(categories)))
    presents = {}
    for i, v in obj.items():
        p = sorted({idx[n] for _, n, _, _ in v})
        presents[i] = p
        for a in p:
            co[a, p] += 1
    np.fill_diagonal(co, 0)
    return presents, co


def question(presents, co, categories, oui):
    p = presents
    if oui:
        c = random.choice(p)
    else:
        poids = co[p].sum(0)
        poids[p] = 0
        if random.random() < 0.2 or poids.sum() == 0:
            poids = np.ones(len(categories)); poids[p] = 0
        c = int(np.random.choice(len(categories), p=poids / poids.sum()))
    return f"is there a {categories[c]}?"


LECTEURS = ThreadPoolExecutor(8)


class Jpegs:

    def __init__(self, noms):
        self.bin = [np.memmap(n + ".bin", np.uint8, "r") if os.path.getsize(n + ".bin") else np.zeros(0, np.uint8)
                    for n in noms]
        self.bornes = [np.load(n + ".idx.npy") for n in noms]
        self.debut = np.cumsum([0] + [len(b) - 1 for b in self.bornes])

    def __len__(self):
        return int(self.debut[-1])

    def ou(self, k):
        m = int(np.searchsorted(self.debut, k, "right")) - 1
        return m, k - self.debut[m]

    def vide(self, k):
        m, j = self.ou(k)
        return self.bornes[m][j + 1] == self.bornes[m][j]

    def __getitem__(self, k):
        import io
        from PIL import Image
        m, j = self.ou(k)
        a, b = self.bornes[m][j], self.bornes[m][j + 1]
        if a == b:
            return np.zeros((IMG, IMG, 3), np.uint8)
        return np.asarray(Image.open(io.BytesIO(self.bin[m][a:b].tobytes())).convert("RGB"))


class Ensemble:

    def __init__(self, *parts):
        self.parts = parts
        self.debut = np.cumsum([0] + [len(p) for p in parts])

    def __len__(self):
        return int(self.debut[-1])

    def __getitem__(self, k):
        m = int(np.searchsorted(self.debut, k, "right")) - 1
        return self.parts[m][k - self.debut[m]]


DEBUT_RECIT = re.compile(
    r"^(?:(?:in|at|on) the (?:center|centre|middle|front|foreground|background|bottom|top|left|right)(?: side)? of the (?:image|picture)[, ]*"
    r"(?:(?:we|i) can see|there (?:is|are))?|(?:in|on) (?:this|the|given) (?:image|picture|photo|photograph|pic|frame|poster)[, ]*"
    r"(?:(?:we|i) (?:can )?(?:see|observe|find|notice)|there (?:is|are)|it is|is|are|i see)?"
    r"|(?:here )?(?:we|i) can (?:see|observe)|this (?:image|picture|photo|is a picture) (?:is|shows|contains|consists of|of)"
    r"|there (?:is|are)|this is|it is|these are)\s+(?:(?:that|an image of|a picture of|the picture of)\s+)?(?:there (?:is|are)\s+)?", re.I)


def nettoyer_recit(t):
    t = re.split(r"\.\s", t.strip())[0].strip().rstrip(".")
    t = DEBUT_RECIT.sub("", t).strip(" ,")
    return t if len(t.split()) >= 2 else None


def vers_tenseur(arr, idx, dev):
    x = torch.from_numpy(np.stack(list(LECTEURS.map(arr.__getitem__, idx)))).to(dev).permute(0, 3, 1, 2).float()
    return x / 127.5 - 1


def augmenter(x, miroir, geometrie, rmin=0.8):
    b, dev = x.shape[0], x.device
    s = torch.where(geometrie, torch.empty(b, device=dev).uniform_(rmin, 1.0), torch.ones(b, device=dev))
    tx = (torch.rand(b, device=dev) * 2 - 1) * (1 - s)
    ty = (torch.rand(b, device=dev) * 2 - 1) * (1 - s)
    sx = s * torch.where(miroir & geometrie & (torch.rand(b, device=dev) < 0.5), -1.0, 1.0)
    z = torch.zeros(b, device=dev)
    theta = torch.stack([torch.stack([sx, z, tx], 1), torch.stack([z, s, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="reflection",
                      align_corners=False)
    x = x * torch.empty(b, 1, 1, 1, device=dev).uniform_(0.8, 1.2) + torch.empty(b, 1, 1, 1, device=dev).uniform_(-0.1, 0.1)
    return x.clamp(-1, 1)


SYN = {
    "person": "person people man men woman women boy boys girl girls child children kid kids guy guys lady ladies player players skier skiers surfer surfers skateboarder snowboarder baby rider couple crowd family",
    "bicycle": "bicycle bike cycle", "car": "car vehicle taxi", "motorcycle": "motorcycle motorbike scooter",
    "airplane": "airplane plane jet aircraft airliner", "bus": "bus buses", "train": "train locomotive",
    "truck": "truck", "boat": "boat ship sailboat kayak canoe", "traffic light": "traffic light|stoplight|stop light|traffic signal",
    "fire hydrant": "hydrant", "stop sign": "stop sign", "parking meter": "parking meter|meter", "bench": "bench",
    "bird": "bird pigeon seagull duck", "cat": "cat kitten kitty", "dog": "dog puppy", "horse": "horse pony",
    "sheep": "sheep lamb", "cow": "cow cattle bull calf", "backpack": "backpack", "umbrella": "umbrella parasol",
    "handbag": "handbag purse bag", "tie": "tie necktie", "suitcase": "suitcase luggage", "skis": "ski skis",
    "sports ball": "ball soccer football baseball basketball", "baseball bat": "bat", "baseball glove": "glove mitt",
    "skateboard": "skateboard", "surfboard": "surfboard|surf board|board", "tennis racket": "racket racquet",
    "wine glass": "wine|glass", "sandwich": "sandwich sub burger", "hot dog": "hot dog|hotdog", "donut": "donut doughnut",
    "cake": "cake cupcake", "couch": "couch sofa", "potted plant": "plant flower", "dining table": "table desk",
    "tv": "tv television monitor screen", "laptop": "laptop computer", "remote": "remote controller",
    "cell phone": "phone cellphone", "oven": "oven stove", "refrigerator": "refrigerator fridge",
    "teddy bear": "teddy|stuffed animal", "hair drier": "hair dryer|hair drier|dryer",
}


def nomme(legende, categorie):
    s = SYN.get(categorie, categorie)
    mots = s.split("|") if "|" in s else s.split()
    return any(re.search(r"\b" + re.escape(m) + r"(s|es)?\b", legende.lower()) for m in mots)


def principaux(F_, n):
    inst = json.load(open(F_["instances_val2017.json"]))
    noms = {c["id"]: c["name"] for c in inst["categories"]}
    best = {}
    for a in inst["annotations"]:
        if not a.get("iscrowd") and a["area"] > best.get(a["image_id"], (0, None))[0]:
            best[a["image_id"]] = (a["area"], noms[a["category_id"]])
    return {i: best[i][1] for i in sorted(best)[:n]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True, help="dossier qui contient toutes les données (COCO, Flickr30k, Visual Genome)")
    ap.add_argument("--sortie", required=True)
    ap.add_argument("--cache", default="/tmp/iridel")
    ap.add_argument("--taille", default="micro", choices=TAILLES)
    ap.add_argument("--minutes", type=float, default=210)
    ap.add_argument("--batch", type=int, default=0, help="0 = 128 par carte graphique")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--sans-augmentation", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--drop-chemin", type=float, default=0.0, help="saute parfois un bloc entier pendant l'entraînement")
    ap.add_argument("--masque-mots", type=float, default=0.0, help="cache une part des mots d'entrée : il doit regarder l'image")
    ap.add_argument("--deja-minutes", type=float, default=0, help="temps déjà passé si la sauvegarde ne le dit pas")
    ap.add_argument("--recadrage", type=float, default=0.8, help="taille minimale du recadrage")
    ap.add_argument("--cache-seulement", action="store_true", help="prépare les images réduites puis s'arrête")
    a = ap.parse_args()
    out = pathlib.Path(a.sortie); out.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.cache).mkdir(parents=True, exist_ok=True)
    dev = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    torch.manual_seed(0); random.seed(0); np.random.seed(0)

    bpe = BPE.load(RACINE / "modeles/tokenizer-16k.json")
    for essai in range(4):
        t0 = time.time()
        F_, D_ = indexer(a.coco)
        print(f"données indexées en {time.time()-t0:.0f} s", flush=True)
        if "captions_train2017.json" in F_:
            break
        print("COCO introuvable, contenu des données :", flush=True)
        for d in sorted(os.listdir(a.coco)):
            sous = os.path.join(a.coco, d)
            print("  ", d, sorted(os.listdir(sous))[:8] if os.path.isdir(sous) else "", flush=True)
        if essai == 3:
            sys.exit("COCO absent : relancer le carnet")
        time.sleep(120)

    chemins, caps, objs, pres = [], [], [], []
    c_ids, c_ch, c_leg, c_obj, cats = coco(F_, D_, "train")
    presents, co = questions_coco(c_obj, cats)
    for i, ch in zip(c_ids, c_ch):
        chemins.append(ch); caps.append(c_leg.get(i, [])); objs.append(c_obj.get(i, [])); pres.append(presents.get(i))
    n_coco = len(chemins)
    f_ch, f_leg = flickr(F_, D_)
    chemins += f_ch; caps += f_leg; objs += [[] for _ in f_ch]; pres += [None] * len(f_ch)
    g_ch, g_obj = genome(F_, D_)
    chemins += g_ch; caps += [[] for _ in g_ch]; objs += g_obj; pres += [None] * len(g_ch)
    posobjs, oiq = list(objs), [None] * len(chemins)
    n_base = len(chemins)
    jp, morceaux = None, sorted(str(p)[:-8] for p in (pathlib.Path(a.cache) / "oi").glob("train-*.idx.npy"))
    oi_json = pathlib.Path(a.coco) / "openimages" / "train.json"
    if morceaux and oi_json.exists():
        jp = Jpegs(morceaux)
        O = json.load(open(oi_json))
        for k in range(min(len(jp), len(O["ids"]))):
            bo = [tuple(b) for b in O["boites"][k]]
            cs = [c for c in (nettoyer_recit(r) for r in O["recits"][k]) if c]
            caps.append(cs); objs.append(bo + [(0, n, 0.5, 0.5) for n in O["oui"][k]]); posobjs.append(bo)
            pres.append(None); oiq.append((O["oui"][k], O["non"][k]) if O["oui"][k] or O["non"][k] else None)
        del O
    n_oi = len(caps) - n_base
    print(f"images : {n_coco} COCO, {len(f_ch)} Flickr30k, {len(g_ch)} Visual Genome, {n_oi} Open Images", flush=True)

    t0 = time.time()
    cap_t = [np.array([encoder(bpe, c) for c in cs], np.int16) if cs else None for cs in caps]
    cap_m = [np.array([not LR.search(c.lower()) for c in cs]) if cs else None for cs in caps]
    obj_t = [np.array(encoder(bpe, liste(o), "<|user|>"), np.int16) if o else None for o in objs]
    pos_t = [np.array(encoder(bpe, places(o), "<|tool|>"), np.int16) if o else None for o in posobjs]
    garde = [k for k in range(len(caps)) if (cap_t[k] is not None or obj_t[k] is not None)
             and not (k >= n_base and jp.vide(k - n_base))]
    del caps, objs, posobjs
    print(f"textes encodés en {time.time()-t0:.0f} s, {len(garde)} images gardées", flush=True)
    tr = cache_images(chemins, f"train-{len(chemins)}", a.cache)
    if jp is not None:
        tr = Ensemble(tr, jp)

    va_ids, va_ch, va_leg, va_obj, _ = coco(F_, D_, "val")
    va = cache_images(va_ch, "val", a.cache)
    if a.cache_seulement:
        print("images réduites prêtes", flush=True)
        return
    test = principaux(F_, a.n_test)
    pos_va = {i: k for k, i in enumerate(va_ids)}
    test_idx = [pos_va[i] for i in test]
    fixe = list(range(min(512, len(va_ids))))
    fixe_txt = torch.tensor([encoder(bpe, va_leg[va_ids[k]][0]) for k in fixe], device=dev)

    model = Iridel(bpe.size, **TAILLES[a.taille]).to(dev)
    blocs = list(model.vision) + list(model.fusion)
    for i, b in enumerate(blocs):
        b.dp = a.drop_chemin * (i + 1) / len(blocs)
    cartes = torch.cuda.device_count() if dev == "cuda" else 1
    net = nn.DataParallel(model) if cartes > 1 else model
    a.batch = a.batch or 128 * cartes
    print(f"{cartes} carte(s) graphique(s), lots de {a.batch} images", flush=True)
    n_vis = sum(p.numel() for b in model.vision for p in b.parameters()) + model.patch.weight.numel() + model.pos.numel()
    print(f"Iridel {a.taille} : {sum(p.numel() for p in model.parameters())/1e6:.1f} M paramètres "
          f"(dont {n_vis/1e6:.1f} M réservés à l'image), appareil {dev}", flush=True)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    rest = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0}],
                            lr=a.lr, betas=(0.9, 0.95))
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    pad = bpe["<|pad|>"]
    ckpt = out / "ckpt.pt"
    pas, vus, meilleure, meilleur = 0, 0, float("inf"), None
    ecoule, journal = 0.0, []
    if ckpt.exists():
        s = torch.load(ckpt, map_location=dev)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); pas, vus = s["pas"], s["vus"]
        meilleure, meilleur = s.get("meilleure", meilleure), s.get("meilleur")
        ecoule, journal = s.get("ecoule", a.deja_minutes * 60), s.get("journal", [])
        print(f"reprise au pas {pas}", flush=True)

    def perte(img, ids, masquer=False):
        entree = ids[:, :-1]
        if masquer and a.masque_mots > 0:
            m = (torch.rand(entree.shape, device=entree.device) < a.masque_mots) & (entree != pad)
            m[:, 0] = False
            entree = entree.masked_fill(m, pad)
        with torch.autocast(dev, torch.float16, enabled=amp):
            lg = net(img, entree)
        return F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1), ignore_index=pad)

    def sauver():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "pas": pas, "vus": vus,
                    "meilleure": meilleure, "meilleur": meilleur,
                    "ecoule": time.time() - debut, "journal": journal}, ckpt.with_suffix(".tmp"))
        ckpt.with_suffix(".tmp").replace(ckpt)

    PARTS = {"decrire": 0.35, "lister": 0.2, "placer": 0.25, "oui_non": 0.2}

    def exemple(k):
        dispo = {"decrire": cap_t[k] is not None, "lister": obj_t[k] is not None,
                 "placer": pos_t[k] is not None, "oui_non": pres[k] is not None or oiq[k] is not None}
        noms = [t for t in PARTS if dispo[t]]
        t = random.choices(noms, [PARTS[n] for n in noms])[0]
        if t == "decrire":
            j = random.randrange(len(cap_t[k]))
            return cap_t[k][j], bool(cap_m[k][j]), True
        if t == "lister":
            return obj_t[k], True, True
        if t == "placer":
            return pos_t[k], False, False
        if oiq[k] is not None:
            o, n_ = oiq[k]
            oui = bool(o) and (not n_ or random.random() < 0.5)
            q = f"is there a {random.choice(o if oui else n_)}?"
        else:
            oui = random.random() < 0.5
            q = question(pres[k], co, cats, oui)
        return np.array(encoder(bpe, f"{q} {'yes' if oui else 'no'}", "<|bot|>"), np.int16), True, True

    budget = a.minutes * 60
    debut, dernier_log, derniere_save = time.time() - ecoule, time.time(), time.time()
    model.train()
    while True:
        frac = (time.time() - debut) / budget
        if frac >= 1:
            break
        lr = a.lr * min(1, (pas + 1) / 500) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = sorted(random.sample(garde, min(a.batch, len(garde))))
        ids, mir, geo = zip(*(exemple(k) for k in idx))
        img = vers_tenseur(tr, idx, dev)
        if not a.sans_augmentation:
            img = augmenter(img, torch.tensor(mir, device=dev), torch.tensor(geo, device=dev), a.recadrage)
        ids = torch.from_numpy(np.stack(ids).astype(np.int64)).to(dev)
        l = perte(img, ids, True)
        opt.zero_grad(set_to_none=True)
        scaler.scale(l).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        pas += 1; vus += len(idx)
        if time.time() - dernier_log > (5 if a.cpu else 120):
            model.eval()
            with torch.no_grad():
                lv = sum(perte(vers_tenseur(va, fixe[i:i+128], dev), fixe_txt[i:i+128]).item()
                         for i in range(0, len(fixe), 128)) / math.ceil(len(fixe) / 128)
            model.train()
            if lv < meilleure:
                meilleure = lv
                meilleur = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            m = (time.time() - debut) / 60
            print(f"pas {pas}  {m:.0f} min  perte {l.item():.3f}  val {lv:.3f}  (meilleure {meilleure:.3f})  "
                  f"lr {lr:.1e}  {vus/(time.time()-debut):.0f} images/s  ({vus/len(garde):.1f} passages)", flush=True)
            journal.append({"pas": pas, "minutes": round(m, 1), "perte": round(l.item(), 4), "val": round(lv, 4)})
            dernier_log = time.time()
        if time.time() - derniere_save > 600:
            sauver(); derniere_save = time.time()
    sauver()
    if meilleur is not None:
        model.load_state_dict(meilleur)
        print(f"test avec le meilleur moment (val {meilleure:.3f})", flush=True)
    torch.save({"model": model.state_dict(), "taille": a.taille, "version": 3}, out / "iridel.pt")

    model.eval()
    fin = bpe["<|end|>"]

    def generer(debut, arr=va, idxs=test_idx):
        r_ = []
        for i in range(0, len(idxs), 100):
            img = vers_tenseur(arr, idxs[i:i+100], dev)
            with torch.autocast(dev, torch.float16, enabled=amp):
                sortie = model.decrire(img, bpe[debut], fin)
            for r in sortie.tolist():
                r_.append(bpe.decode(r[:r.index(fin)] if fin in r else r).strip())
        return r_

    @torch.no_grad()
    def vraisemblance(idx, seqs, arr=va):
        r_ = []
        for i in range(0, len(idx), 100):
            img = vers_tenseur(arr, idx[i:i+100], dev)
            ids = torch.tensor(seqs[i:i+100], device=dev)
            with torch.autocast(dev, torch.float16, enabled=amp):
                lg = model(img, ids[:, :-1]).float()
            lp = torch.log_softmax(lg, -1).gather(-1, ids[:, 1:, None])[..., 0]
            r_ += (lp * (ids[:, 1:] != pad)).sum(1).tolist()
        return r_

    descr, listes, placesl = generer("<|doc|>"), generer("<|user|>"), generer("<|tool|>")
    cats_t = list(test.values())
    humain = [va_leg[i][0] for i in test]
    ok_m = [nomme(d, c) for d, c in zip(descr, cats_t)]
    ok_l = [nomme(d, c) for d, c in zip(listes, cats_t)]
    ok_h = [nomme(h, c) for h, c in zip(humain, cats_t)]
    plus = max(set(cats_t), key=cats_t.count)
    sans = [k for k, c in enumerate(cats_t) if c != plus]

    vrais = [{n for _, n, _, _ in va_obj.get(i, [])} for i in test]

    def chair(textes):
        cites = faux = images_faux = 0
        for t, v in zip(textes, vrais):
            m = {c for c in cats if nomme(t, c)}
            f = m - v
            cites += len(m); faux += len(f); images_faux += bool(f)
        return round(faux / max(1, cites), 3), round(images_faux / len(textes), 3)

    random.seed(1); np.random.seed(1)
    idx_q, oui_q, non_q, attendu = [], [], [], []
    cidx = {c: k for k, c in enumerate(cats)}
    for n, k in enumerate(test_idx):
        p = sorted({cidx[x] for x in vrais[n]})
        if not p:
            continue
        for rep in (True, False):
            base = question(p, co, cats, rep)
            idx_q.append(k)
            oui_q.append(encoder(bpe, base + " yes", "<|bot|>")); non_q.append(encoder(bpe, base + " no", "<|bot|>"))
            attendu.append(rep)
    dit_oui = [o > n for o, n in zip(vraisemblance(idx_q, oui_q), vraisemblance(idx_q, non_q))]
    pope = sum(d == e for d, e in zip(dit_oui, attendu)) / len(attendu)

    vus_p = justes = 0
    for t, i, c in zip(placesl, test, cats_t):
        gt = max((o for o in va_obj.get(i, []) if o[1] == c), key=lambda o: o[0], default=None)
        for item in t.split(","):
            m = re.match(r"\s*(.+?)\s+(\d)\s+(\d)\s*$", item)
            if m and gt and nomme(m.group(1), c):
                vus_p += 1
                justes += abs(int(m.group(2)) - int(gt[2] * 10)) <= 1 and abs(int(m.group(3)) - int(gt[3] * 10)) <= 1
                break

    res_oi, lignes_oi = {}, []
    vm = sorted(str(p)[:-8] for p in (pathlib.Path(a.cache) / "oi").glob("val-*.idx.npy"))
    vo = pathlib.Path(a.coco) / "openimages" / "val.json"
    if vm and vo.exists():
        V, vj = json.load(open(vo)), Jpegs(vm)
        ok = [k for k in range(min(len(vj), len(V["ids"]))) if not vj.vide(k) and V["oui"][k] and V["non"][k]][:a.n_test]
        l_oi, d_oi = generer("<|user|>", vj, ok), generer("<|doc|>", vj, ok)
        juste = faux = cites = 0
        sortes = set()
        for t, k in zip(l_oi, ok):
            o, n_ = set(V["oui"][k]), set(V["non"][k])
            for x in {x.strip() for x in t.split(",") if x.strip()}:
                cites += 1
                if x in o:
                    juste += 1; sortes.add(x)
                elif x in n_:
                    faux += 1
        random.seed(2)
        idx_q, oui_q, non_q, attendu = [], [], [], []
        for k in ok:
            for rep_, src in ((True, V["oui"][k]), (False, V["non"][k])):
                base = f"is there a {random.choice(src)}?"
                idx_q.append(k); attendu.append(rep_)
                oui_q.append(encoder(bpe, base + " yes", "<|bot|>")); non_q.append(encoder(bpe, base + " no", "<|bot|>"))
        dit = [o > n for o, n in zip(vraisemblance(idx_q, oui_q, vj), vraisemblance(idx_q, non_q, vj))]
        res_oi = {"oi_images_test": len(ok),
                  "oi_oui_non_justes": round(sum(d == e for d, e in zip(dit, attendu)) / len(attendu), 3),
                  "oi_oui_non_part_de_oui": round(sum(dit) / len(dit), 3),
                  "oi_liste_justes_parmi_verifies": round(juste / max(1, juste + faux), 3),
                  "oi_liste_verifies_presents_parmi_cites": round(juste / max(1, cites), 3),
                  "oi_sortes_de_choses_reconnues": len(sortes)}
        from PIL import Image
        (out / "exemples").mkdir(exist_ok=True)
        for n, k in enumerate(ok[:30]):
            Image.fromarray(vj[k]).save(out / "exemples" / f"oi-{n:02d}.jpg", quality=90)
            lignes_oi.append(f"| oi-{n:02d}.jpg | {d_oi[n]} | {l_oi[n]} | {V['recits'][k][0][:160]} |")
        (out / "exemples-oi.md").write_text("| image | Iridel | objets vus | humain |\n|---|---|---|---|\n" + "\n".join(lignes_oi) + "\n")

    res = {
        **res_oi,
        "images_test": len(cats_t),
        "iridel": round(sum(ok_m) / len(cats_t), 3),
        "iridel_liste": round(sum(ok_l) / len(cats_t), 3),
        "humain": round(sum(ok_h) / len(cats_t), 3),
        "aveugle": round(cats_t.count(plus) / len(cats_t), 3),
        "objet_le_plus_frequent": plus,
        f"iridel_sans_{plus}": round(sum(ok_m[k] for k in sans) / max(1, len(sans)), 3),
        f"iridel_liste_sans_{plus}": round(sum(ok_l[k] for k in sans) / max(1, len(sans)), 3),
        f"humain_sans_{plus}": round(sum(ok_h[k] for k in sans) / max(1, len(sans)), 3),
        "pope_justes": round(pope, 3),
        "pope_part_de_oui": round(sum(dit_oui) / len(dit_oui), 3),
        "chair_description": chair(descr),
        "chair_liste": chair(listes),
        "chair_humain": chair(humain),
        "places_objet_principal_trouve": round(vus_p / len(cats_t), 3),
        "places_justes_a_une_case": round(justes / max(1, vus_p), 3),
        "meilleure_val": round(meilleure, 4),
        "pas": pas, "images_vues": vus, "minutes": round((time.time() - debut) / 60, 1),
        "parametres_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "journal": journal,
    }
    (out / "resultats.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    ex = out / "exemples"; ex.mkdir(exist_ok=True)
    from PIL import Image
    lignes = []
    for k in range(min(40, len(cats_t))):
        Image.fromarray(np.asarray(va[test_idx[k]])).save(ex / f"{k:02d}.jpg", quality=90)
        lignes.append(f"| {k:02d}.jpg | {cats_t[k]} | {'oui' if ok_m[k] else 'non'} | {descr[k]} | {listes[k]} | "
                      f"{placesl[k]} | {humain[k]} |")
    (out / "exemples.md").write_text("| image | objet principal | nommé ? | Iridel | objets vus | places | humain |\n"
                                     "|---|---|---|---|---|---|---|\n" + "\n".join(lignes) + "\n")
    print("RESULTATS " + json.dumps({k: v for k, v in res.items() if k != "journal"}, ensure_ascii=False), flush=True)
    print("IRIDEL FINI", flush=True)


if __name__ == "__main__":
    main()
