# DEPN (Deep Embedded Prototype Network)

Reference implementation of DEPN from: [*Toward Faithful Case-Based Reasoning Through Learning Prototypes in a Nearest Neighbor-Friendly Space*, Omid Davoodi & Majid Komeili, ICLR 2022.](https://iclr.cc/virtual/2022/poster/6132)

DEPN is an interpretable prototype-based classifier. A backbone encoder learns an embedding space with the MsDNN loss (Chauhan et al., 2021), a
variation of triplet loss built on Gaussian-weighted positive/negative means, chosen because it preserves (unlabelled) subclass neighbourhoods.
On top of that frozen embedding, a set of learned prototypes and a linear layer over their distances to the input produce the class
prediction. The explanation for a prediction is the nearest training sample to the closest same-class prototype which is cached during training time.

## Method summary

Training has two stages:

1. **Stage 1: Embedding Learning.** The encoder (optionally with a decoder, for DEPN-A) is trained with the MsDNN loss `-mean(logsigmoid(-(||x-pos||² - ||x-neg||²)))`, where `pos`/`neg` are Gaussian-affinity-weighted means of the "same-superclass"/"different-superclass" samples in the batch. Paper Table 1: 50 epochs, σ = 0.128 (best for MsDNN-AE), Adam.
2. **Stage 2: Prototype Learning.** The encoder is frozen. Prototypes are initialised at random training-sample embeddings, the classifier is zeroed, and both are trained with

```
L = 10·CE(logits, y) + 10·r1 + 1·r2
r1 = mean over samples of distance to nearest same-superclass prototype
r2 = mean over prototypes of distance to nearest sample in the batch
```

Afterwards each prototype is pushed onto its nearest training sample. At inference, the superclass is the classifier output and the explanation is that sample's nearest same-superclass prototype.

The experiments collapse the ten classes into two superclasses (first five vs. last five) and only use the fine labels for evaluation ("Fine" accuracy); training always sees superclasses only.

## Usage

```bash
pip install -r requirements.txt   # use the PyTorch build matching your hardware

# Full DEPN-A run (downloads MNIST once):
python train_depn.py --dataset mnist --download --mode depn-a \
    --epochs-stage1 50 --epochs-stage2 30 --sigma 0.128 \
    --weight-ce 10 --weight-r1 10 --weight-r2 1 \
    --num-prototypes 30 --batch-size 250

# Plain DEPN (MsDNN without the autoencoder term):
python train_depn.py --dataset mnist --mode depn \
    --epochs-stage1 50 --epochs-stage2 30 --sigma 0.128 \
    --weight-ce 10 --weight-r1 10 --weight-r2 1 \
    --num-prototypes 30 --batch-size 250
```

Useful options: `--nn-eval` also reports the embedding nearest-neighbour accuracies (C-NN / F-NN), `--finetune-epochs N` enables the paper's optional classifier-only fine-tuning after the push, `--checkpoint PATH` saves the model and prototype samples, and `--device cpu|cuda` overrides device selection.

## Adapting to another image dataset

Everything except the network definition is dataset-independent:

1. Add an entry to `DATASETS` in `train_depn.py` (torchvision dataset class, channel count, image size). MNIST and Fashion-MNIST are preconfigured.
2. If the input size/channels change the feature-map sizes, edit `Encoder`/`Decoder`: keep the contract "image batch -> embedding vector" and make the decoder output the input size. Four stride-2 convs turn 28x28 into 2x2 feature maps; adjust strides/padding (or `embedding_hw`) for other sizes.
3. If your classes don't group as "first five vs. last five", change `classes_per_superclass` in the `DatasetSpec` (or replace `coarse_labels`).
4. You can use pre-trained backbones for the network as long as you add the prototype layer to the end of it.

## Experimental option: neighbourhood anchoring (not in the paper)

`--anchor-weight λ` (default 0, off) adds a term to the stage-1 loss that penalises drift of the label-aware neighbourhood distribution away from the *initial* encoder's: with `q` the same-superclass affinity distribution in a frozen snapshot of the encoder at initialization and `p` the same quantity in the current embedding, the term is `λ · mean KL(q ‖ p)`.

The intent is to let MsDNN separate superclasses without churning intra-class neighbourhood structure that the coarse loss cannot see. `--anchor-sigma` sets the teacher affinities' scale (default: same as `--sigma`; the initial embedding's distance scale is typically larger, so a larger value gives a smoother teacher). This is an experimental extension, not part of DEPN as published.

## License

MIT - see [LICENSE](LICENSE).
