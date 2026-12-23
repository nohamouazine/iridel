# Iridel

A small model that learns to see. 90M parameters, no pretrained image encoder.

Give it a photo, it describes it, lists the objects, says where they are, and answers yes/no questions about them.

## Iridel 5: it knows twice as many things

Iridel 4 learned from COCO, Flickr30k and Visual Genome, where photos are mostly about 80 kinds of objects. Iridel 5 also learned from 504,000 Open Images photos, described by people and labelled with thousands of kinds of things.

Test: 1,000 Open Images validation photos it never saw, with labels checked by people.

| | Iridel 4 | Iridel 5 |
|---|---|---|
| kinds of things it named correctly | 82 | **174** |
| yes/no questions right (half about an absent thing) | 53.0% | **62.4%** |
| listed things that are really in the photo | 10.8% | **32.6%** |

Some answers of Iridel 5 on unseen photos:

| Iridel 5 | objects it listed |
|---|---|
| a plane on the runway | fixed-wing aircraft, airplane, vehicle |
| a helicopter flying in the sky (it was a plane) | fixed-wing aircraft, vehicle, aircraft |
| a fish in the water | fish, aquarium, reef, animal |
| a tree with red color fruits and green leaves | tree, fruit, food, plant |
| a dog on the grass | dog, carnivore, animal |

## On COCO

Test: 1,000 COCO 2017 validation images it never saw.

| | Iridel 2 | Iridel 3 | Iridel 4 | Iridel 5 | human |
|---|---|---|---|---|---|
| main object named in the description | 56.7% | 53.4% | **62.4%** | 58.4% | 78.8% |
| main object in the object list | 58.9% | 56.9% | 64.6% | **65.4%** | |
| yes/no questions right (half about an absent object) | | 79.4% | **81.6%** | 78.9% | |
| described objects that are not in the image | | 43.4% | **37.8%** | 40.0% | 13.0% |
| main object placed right, within one cell of a 10×10 grid | | 67.7% | 70.7% | **75.5%** | |

Always answering "person" gets 32.9% on the first line.

With the same compute (about 3 hours on one H100), Iridel 5 spreads its learning over many more kinds of things, so it is a bit weaker than Iridel 4 on COCO's 80 objects. It still describes objects that are not there.

A mistake I found after training: the Open Images photos were stored as JPEG and the others were not, so Iridel 5 partly learned to tell the two sources apart. On a JPEG copy of a photo it lists more kinds of things. Using a JPEG copy for the object list helps. Iridel 6 will store every photo the same way.

Iridel 4 has a twice bigger image part than Iridel 3, drops whole blocks at random during training, hides 15% of the input words so it has to look at the photo, and crops harder. Iridel 1 (COCO only, one GPU) reached 48.4% on the first COCO line.

## How it works

- Image cut into 16×16 patches (160×160 input), learned positions.
- 8 image-only blocks, then 8 shared image + text blocks that write the answer token by token.
- Four tasks, each with its own start token: describe, list objects, list objects with their place on a 10×10 grid, answer "is there a ...?".
- Data: COCO 2017 (captions and objects), Flickr30k (captions), Visual Genome (objects, without the images already in COCO), Open Images V7 (Localized Narratives descriptions, human-verified labels, boxes).

## Try it

In your browser: [noham.is-a.dev/iridel](https://noham.is-a.dev/iridel/). It runs on your device, the photo is not sent anywhere. The code is in `web/`: weights in int8 (`web/exporter.py`, 91 MB) and a small JavaScript engine that gives the same answers as PyTorch.

On your own machine:

```bash
pip install torch numpy pillow
python iridel/telephone.py iridel-5.pt
```

Then open the address it prints, on your phone or computer (same wifi), and take or upload a photo.

The weights (`iridel-5.pt`, fp16, 181 MB; older: `iridel-2.pt` to `iridel-4.pt`) are in the [releases](https://github.com/nohamouazine/iridel/releases).

## Train it

```bash
python iridel/iridel.py --coco <folder with COCO, Flickr30k, Visual Genome and openimages/*.json> --sortie out --taille base --drop-chemin 0.1 --masque-mots 0.15 --recadrage 0.6 --minutes 170
```

## Data credits

Open Images annotations by Google, CC BY 4.0; images listed by Open Images as CC BY 2.0. Localized Narratives by Google, CC BY 4.0. COCO annotations CC BY 4.0. Visual Genome CC BY 4.0. Flickr30k for research use.

## License

Apache 2.0. Made by [Noham Ouazine](https://noham.is-a.dev).
