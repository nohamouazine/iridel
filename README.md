# Iridel

A small model that learns to see. 90M parameters, no pretrained image encoder.

Give it a photo, it describes it, lists the objects, says where they are, and answers yes/no questions about them.

## Results

Test: 1,000 COCO 2017 validation images it never saw.

| | Iridel 2 | Iridel 3 | Iridel 4 | human |
|---|---|---|---|---|
| main object named in the description | 56.7% | 53.4% | **62.4%** | 78.8% |
| main object in the object list | 58.9% | 56.9% | **64.6%** | |
| yes/no questions right (half about an absent object) | | 79.4% | **81.6%** | |
| described objects that are not in the image | | 43.4% | **37.8%** | 13.0% |
| main object placed right, within one cell of a 10×10 grid | | 67.7% | **70.7%** | |

Always answering "person" gets 32.9% on the first line. Leaving out the images where the main object is a person, Iridel 4 gets 45.8% (Iridel 3: 33.2%).

Iridel 3 learned its training captions too well and leaned on them instead of the image. Iridel 4 has a twice bigger image part (8 blocks instead of 4), drops whole blocks at random during training, hides 15% of the input words so it has to look at the photo, and crops harder. 2 hours on one H100.

It still describes objects that are not there, less often than before.

Some answers of Iridel 4 on unseen images:

| main object | Iridel 4 |
|---|---|
| bus | a double decker bus driving down a street |
| stop sign | a stop sign with a sticker on it |
| cat | a cat laying on top of a computer keyboard |
| refrigerator | a kitchen with a refrigerator and a stove |
| airplane | a bunch of birds flying over a body of water (wrong) |

Iridel 1 (COCO only, one GPU) reached 48.4% on the first line.

## How it works

- Image cut into 16×16 patches (160×160 input), learned positions.
- 8 image-only blocks, then 8 shared image + text blocks that write the answer token by token.
- Four tasks, each with its own start token: describe, list objects, list objects with their place on a 10×10 grid, answer "is there a ...?".
- Data: COCO 2017 (captions and objects), Flickr30k (captions), Visual Genome (objects, without the images already in COCO).

## Try it

```bash
pip install torch numpy pillow
python iridel/telephone.py iridel-4.pt
```

Then open the address it prints, on your phone or computer (same wifi), and take or upload a photo.

The weights (`iridel-4.pt`, fp16, 181 MB; older: `iridel-2.pt`, `iridel-3.pt`) are in the [releases](https://github.com/nohamouazine/iridel/releases).

## Train it

```bash
python iridel/iridel.py --coco <folder with COCO, Flickr30k and Visual Genome> --sortie out --taille base --drop-chemin 0.1 --masque-mots 0.15 --recadrage 0.6 --minutes 120
```

## License

Apache 2.0. Made by [Noham Ouazine](https://noham.is-a.dev).
