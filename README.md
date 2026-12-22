# Iridel

A tiny model that learns to see. 47M parameters, no pretrained image encoder, trained on two free T4 GPUs.

Give it a photo, it describes it, lists the objects, says where they are, and answers yes/no questions about them.

## Results

Test: 1,000 COCO 2017 validation images it never saw.

| | Iridel 2 | Iridel 3 | human |
|---|---|---|---|
| main object named in the description | **56.7%** | 53.4% | 78.8% |
| main object in the object list | 58.9% | 56.9% | |
| yes/no questions right (half about an absent object) | | **79.4%** | |
| described objects that are not in the image | | 43.4% | 13.0% |
| main object placed right, within one cell of a 10×10 grid | | 67.7% | |

Always answering "person" gets 32.9% on the first line.

Iridel 3 learns two more tasks (yes/no and positions) with the same compute, so it names the main object a bit less often. It also still describes objects that are not there: it learned its training captions too well. Iridel 4 is bigger and trained against that.

Some answers of Iridel 3 on unseen images:

| main object | Iridel 3 |
|---|---|
| bus | a red double decker bus driving down a street |
| bear | a brown bear is laying down in the grass |
| refrigerator | a kitchen with a stove and a refrigerator |
| train | a cat is sitting on a table next to a laptop (wrong) |
| zebra | a street sign with a building in the background (wrong) |

Iridel 1 (COCO only, one GPU) reached 48.4% on the first line.

## How it works

- Image cut into 16×16 patches (160×160 input), learned positions.
- 4 image-only blocks, then 8 shared image + text blocks that write the answer token by token.
- Four tasks, each with its own start token: describe, list objects, list objects with their place on a 10×10 grid, answer "is there a ...?".
- Data: COCO 2017 (captions and objects), Flickr30k (captions), Visual Genome (objects, without the images already in COCO).

## Try it

```bash
pip install torch numpy pillow
python iridel/telephone.py iridel-3.pt
```

Then open the address it prints, on your phone or computer (same wifi), and take or upload a photo.

The weights (`iridel-2.pt`, `iridel-3.pt`, fp16, 95 MB each) are in the [releases](https://github.com/nohamouazine/iridel/releases).

## Train it

```bash
python iridel/iridel.py --coco <folder with COCO, Flickr30k and Visual Genome> --sortie out --minutes 360
```

## License

Apache 2.0. Made by [Noham Ouazine](https://noham.is-a.dev).
