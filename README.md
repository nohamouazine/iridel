# Iridel

A tiny model that learns to see. 47M parameters, no pretrained image encoder, trained on two free T4 GPUs.

Give it a photo, it describes it, lists the objects, says where they are, and answers yes/no questions about them.

## Results (Iridel 2)

Test: 1,000 COCO 2017 validation images it never saw. For each one, does the description name the main object (the largest annotated one)?

| | main object named |
|---|---|
| Iridel 2 | **56.7%** |
| Iridel 2, object list | 58.9% |
| always answering "person" | 32.9% |
| human caption | 78.8% |

Without the images where the main object is a person: 38.3% (list: 43.1%), human 72.0%.

Some answers on unseen images:

| main object | Iridel |
|---|---|
| refrigerator | a kitchen with a refrigerator and a microwave |
| bear | a bear that is laying down on some grass |
| stop sign | a stop sign with a sticker on it |
| bed | a living room with a couch and a tv (wrong) |
| teddy bear | a dog is sleeping on a couch with a remote (wrong) |

Iridel 1 (COCO only, one GPU) reached 48.4%. Iridel 3 adds positions and yes/no questions, results soon.

## How it works

- Image cut into 16×16 patches (160×160 input), learned positions.
- 4 image-only blocks, then 8 shared image + text blocks that write the answer token by token.
- Four tasks, each with its own start token: describe, list objects, list objects with their place on a 10×10 grid, answer "is there a ...?".
- Data: COCO 2017 (captions and objects), Flickr30k (captions), Visual Genome (objects, without the images already in COCO).

## Try it

```bash
pip install torch numpy pillow
python iridel/telephone.py iridel-2.pt
```

Then open the address it prints, on your phone or computer (same wifi), and take or upload a photo.

The weights (`iridel-2.pt`, fp16, 95 MB) are in the [releases](https://github.com/nohamouazine/iridel/releases).

## Train it

```bash
python iridel/iridel.py --coco <folder with COCO, Flickr30k and Visual Genome> --sortie out --minutes 360
```

## License

Apache 2.0. Made by [Noham Ouazine](https://noham.is-a.dev).
