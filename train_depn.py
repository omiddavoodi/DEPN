#!/usr/bin/env python3
import argparse
import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torchvision.utils import save_image


# ---------------------------------------------------------------------------
# Dataset configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DatasetSpec:
    cls: type
    in_channels: int
    image_size: int
    num_fine_classes: int = 10
    classes_per_superclass: int = 5


DATASETS = {
    "mnist": DatasetSpec(datasets.MNIST, in_channels=1, image_size=28),
    "fashion-mnist": DatasetSpec(datasets.FashionMNIST, in_channels=1, image_size=28),
}


def coarse_labels(fine_labels: torch.Tensor, classes_per_superclass: int = 5) -> torch.Tensor:
    """Map fine class labels to superclass labels (``fine // 5`` for MNIST)."""
    return fine_labels // classes_per_superclass


# ---------------------------------------------------------------------------
# Network definition -- EDIT HERE to change the backbone.
# ---------------------------------------------------------------------------

def make_activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "leakyrelu":
        return nn.LeakyReLU()
    raise ValueError(f"unknown activation {name!r}")


class Encoder(nn.Module):
    def __init__(self, in_channels: int = 1, embedding_channels: int = 10,
                 embedding_hw=(2, 2), activation: str = "relu", init_std: float = 0.1):
        super().__init__()
        self.embedding_shape = (embedding_channels, embedding_hw[0], embedding_hw[1])
        self.embedding_dim = embedding_channels * embedding_hw[0] * embedding_hw[1]

        channels = [in_channels, 32, 32, 32, embedding_channels]
        self.convs = nn.ModuleList(
            nn.Conv2d(channels[i], channels[i + 1], kernel_size=3, stride=2)
            for i in range(4)
        )
        self.activations = nn.ModuleList(make_activation(activation) for _ in range(4))
        for conv in self.convs:
            nn.init.normal_(conv.weight, std=init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv, act in zip(self.convs, self.activations):
            x = F.pad(x, (0, 2, 0, 2), mode="replicate")
            x = act(conv(x))
        return x.flatten(start_dim=1)


class Decoder(nn.Module):
    """Mirror of :class:`Encoder`; reconstructs the input image."""

    def __init__(self, out_channels: int = 1, embedding_channels: int = 10,
                 embedding_hw=(2, 2), activation: str = "relu"):
        super().__init__()
        self.embedding_shape = (embedding_channels, embedding_hw[0], embedding_hw[1])
        layers = [
            nn.ConvTranspose2d(embedding_channels, 32, kernel_size=4, stride=2, padding=1),
            make_activation(activation),
            nn.ConvTranspose2d(32, 32, kernel_size=3, stride=2, padding=1),
            make_activation(activation),
            nn.ConvTranspose2d(32, 32, kernel_size=4, stride=2, padding=1),
            make_activation(activation),
            nn.ConvTranspose2d(32, out_channels, kernel_size=4, stride=2, padding=1),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        x = embeddings.view(-1, *self.embedding_shape)
        return self.net(x)


class ModelOutput(NamedTuple):
    logits: torch.Tensor        # (batch, num_superclasses), pre-softmax
    reconstruction: torch.Tensor  # (batch, channels, H, W) or None
    distances: torch.Tensor     # (batch, num_prototypes), squared distances
    embeddings: torch.Tensor    # (batch, embedding_dim)


class DEPNNet(nn.Module):
    """Encoder + (optional) decoder + prototype layer + linear classifier."""

    def __init__(self, encoder: Encoder, decoder: Optional[Decoder],
                 num_prototypes: int, num_superclasses: int,
                 sigmoid_output: bool = False, prototype_init_std: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.sigmoid_output = sigmoid_output
        # Placeholder values; initialise_prototypes() replaces them with
        # actual training embeddings before stage 2 (paper section 2.1).
        self.prototypes = nn.Parameter(
            torch.randn(num_prototypes, encoder.embedding_dim) * prototype_init_std
        )
        # Zero-initialised here; the original scripts also zeroed the
        # classifier before stage 2.
        self.fc = nn.Linear(num_prototypes, num_superclasses)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> ModelOutput:
        embeddings = self.encoder(x)
        reconstruction = self.decoder(embeddings) if self.decoder is not None else None
        distances = torch.cdist(embeddings, self.prototypes).pow(2)
        logits = self.fc(distances)
        if self.sigmoid_output:
            logits = torch.sigmoid(logits)
        return ModelOutput(logits, reconstruction, distances, embeddings)


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def msdnn_loss(embeddings: torch.Tensor, labels: torch.Tensor,
               sigma: float, sigma_neg: Optional[float] = None) -> torch.Tensor:
    """MsDNN loss (Chauhan et al., 2021) on a batch of embeddings.

    For each sample, Gaussian affinities ``exp(-d / sigma)`` over the
    other samples in the batch define a positive mean (same-class samples)
    and a negative mean (different-class samples).  The loss pushes the
    sample towards its positive mean and away from its negative mean:

        -mean(logsigmoid(-(||x - pos||^2 - ||x - neg||^2)))

    Samples with no positive or no negative neighbour in the batch are
    excluded from the mean.
    """
    if sigma_neg is None:
        sigma_neg = sigma
    batch_size = embeddings.shape[0]
    same_class = labels.unsqueeze(0) == labels.unsqueeze(1)
    eye = torch.eye(batch_size, dtype=torch.bool, device=embeddings.device)
    other = ~eye

    distances = torch.cdist(embeddings, embeddings).pow(2)

    pos_affinity = torch.exp(-distances / sigma) * (same_class & other)
    neg_affinity = torch.exp(-distances / sigma_neg) * (~same_class & other)

    pos_sum = pos_affinity.sum(dim=1)
    neg_sum = neg_affinity.sum(dim=1)
    valid = (pos_sum > 0) & (neg_sum > 0)
    if not torch.any(valid):
        return embeddings.sum() * 0.0

    pos_mean = (pos_affinity / pos_sum.clamp_min(1e-12).unsqueeze(1)) @ embeddings
    neg_mean = (neg_affinity / neg_sum.clamp_min(1e-12).unsqueeze(1)) @ embeddings

    pos_dist = (embeddings - pos_mean).pow(2).sum(dim=1)
    neg_dist = (embeddings - neg_mean).pow(2).sum(dim=1)
    basic = pos_dist - neg_dist
    return -torch.mean(F.logsigmoid(-basic[valid]))


def neighbourhood_anchor_loss(embeddings: torch.Tensor, anchor_embeddings: torch.Tensor,
                              labels: torch.Tensor, sigma: float,
                              anchor_sigma: float) -> torch.Tensor:
    """Experimental (not in the paper): penalise drift of the label-aware
    neighbourhood distribution away from the initial embedding's.

    For each sample, build softmax affinity distributions over its
    same-superclass batch-mates (excluding itself) in the current embedding
    and in the frozen initial ("anchor") embedding, and return the mean
    KL(anchor || current) over samples that have same-class neighbours.
    This anchors intra-class neighbourhood structure to the original
    embedding while leaving inter-class separation to the MsDNN term.
    """
    batch_size = embeddings.shape[0]
    same_class = labels.unsqueeze(0) == labels.unsqueeze(1)
    eye = torch.eye(batch_size, dtype=torch.bool, device=embeddings.device)
    mask = same_class & ~eye

    def affinities(emb: torch.Tensor, scale: float):
        distances = torch.cdist(emb, emb).pow(2)
        values = torch.exp(-distances / scale) * mask
        return values, values.sum(dim=1)

    student, student_sum = affinities(embeddings, sigma)
    teacher, teacher_sum = affinities(anchor_embeddings, anchor_sigma)
    valid = (teacher_sum > 0) & (student_sum > 0)
    if not torch.any(valid):
        return embeddings.sum() * 0.0

    teacher = teacher / teacher_sum.clamp_min(1e-12).unsqueeze(1)
    student = student / student_sum.clamp_min(1e-12).unsqueeze(1)
    teacher = teacher.clamp_min(1e-12)
    student = student.clamp_min(1e-12)
    kl = torch.sum(teacher * (torch.log(teacher) - torch.log(student)), dim=1)
    return torch.mean(kl[valid])


def r1_loss(distances: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Paper Eq. 2: each sample to its nearest same-superclass prototype.

    A prototype's superclass for a batch is the superclass of its nearest
    sample in that batch.  Samples with no same-class prototype in the
    batch are excluded from the mean.
    """
    prototype_labels = labels[torch.argmin(distances, dim=0)]
    same_class = prototype_labels.unsqueeze(0) == labels.unsqueeze(1)
    masked = torch.where(same_class, distances, torch.full_like(distances, float("inf")))
    mins, _ = torch.min(masked, dim=1)
    valid = torch.isfinite(mins)
    if not torch.any(valid):
        return distances.sum() * 0.0
    return torch.mean(mins[valid])


def r2_loss(distances: torch.Tensor) -> torch.Tensor:
    """Paper Eq. 3: each prototype to its nearest sample in the batch."""
    return torch.mean(torch.min(distances, dim=0)[0])


def stage1_loss(output: ModelOutput, inputs: torch.Tensor, labels: torch.Tensor,
                sigma: float, sigma_neg: Optional[float], ae_weight: float) -> torch.Tensor:
    loss = msdnn_loss(output.embeddings, labels, sigma, sigma_neg)
    if ae_weight > 0:
        if output.reconstruction is None:
            raise ValueError("ae_weight > 0 requires a decoder")
        loss = loss + ae_weight * F.mse_loss(output.reconstruction, inputs)
    return loss


def stage2_loss(output: ModelOutput, labels: torch.Tensor,
                weight_ce: float, weight_r1: float, weight_r2: float):
    """Total stage-2 loss plus its components, for logging."""
    ce = F.cross_entropy(output.logits, labels)
    r1 = r1_loss(output.distances, labels)
    r2 = r2_loss(output.distances)
    total = weight_ce * ce + weight_r1 * r1 + weight_r2 * r2
    return total, {"ce": ce, "r1": r1, "r2": r2}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def build_loaders(spec: DatasetSpec, data_dir: str, batch_size: int,
                  download: bool, seed: int, num_workers: int):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * spec.in_channels, (0.5,) * spec.in_channels),
    ])
    full_train = spec.cls(data_dir, train=True, download=download, transform=transform)
    test = spec.cls(data_dir, train=False, download=download, transform=transform)

    train_size = int(0.9 * len(full_train))
    generator = torch.Generator().manual_seed(seed)
    train, valid = torch.utils.data.random_split(
        full_train, [train_size, len(full_train) - train_size], generator=generator
    )

    def loader(dataset, shuffle):
        return torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle,
            num_workers=num_workers, generator=generator if shuffle else None,
        )

    return loader(train, True), loader(valid, False), loader(test, False)


def iter_batches(loader, max_batches: Optional[int]):
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        yield batch


# ---------------------------------------------------------------------------
# Training stages
# ---------------------------------------------------------------------------

def set_requires_grad(module: nn.Module, requires_grad: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(requires_grad)


def train_stage1(model: DEPNNet, loader, device, epochs: int, lr: float,
                 sigma: float, sigma_neg: Optional[float], ae_weight: float,
                 classes_per_superclass: int, max_batches: Optional[int],
                 anchor_weight: float = 0.0, anchor_sigma: Optional[float] = None) -> None:
    """Learn the embedding space with MsDNN (+ optional autoencoder loss).

    With ``anchor_weight > 0`` (experimental, not in the paper), a frozen
    snapshot of the encoder at initialization provides teacher
    neighbourhoods and each batch's loss gains
    ``anchor_weight * neighbourhood_anchor_loss(...)``.
    """
    params = list(model.encoder.parameters())
    if model.decoder is not None and ae_weight > 0:
        params += list(model.decoder.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)

    anchor_encoder = None
    if anchor_weight > 0:
        anchor_encoder = copy.deepcopy(model.encoder).eval()
        set_requires_grad(anchor_encoder, False)
        if anchor_sigma is None:
            anchor_sigma = sigma

    for epoch in range(epochs):
        model.train()
        total_loss, total_anchor, seen = 0.0, 0.0, 0
        for inputs, fine_labels in iter_batches(loader, max_batches):
            inputs = inputs.to(device)
            labels = coarse_labels(fine_labels, classes_per_superclass).to(device)
            if torch.unique(labels).shape[0] < 2:
                continue  # MsDNN needs both positive and negative neighbours
            optimizer.zero_grad()
            output = model(inputs)
            loss = stage1_loss(output, inputs, labels, sigma, sigma_neg, ae_weight)
            if anchor_encoder is not None:
                with torch.no_grad():
                    anchor_embeddings = anchor_encoder(inputs)
                anchor_loss = neighbourhood_anchor_loss(
                    output.embeddings, anchor_embeddings, labels, sigma, anchor_sigma)
                loss = loss + anchor_weight * anchor_loss
                total_anchor += anchor_loss.item()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            seen += 1
        message = f"[stage 1] epoch {epoch + 1}/{epochs} loss: {total_loss / max(seen, 1):.4f}"
        if anchor_encoder is not None:
            message += f" (anchor: {total_anchor / max(seen, 1):.4f})"
        print(message)


def initialise_prototypes(model: DEPNNet, loader, device, num_prototypes: int) -> None:
    """Set prototype positions to embeddings of random training samples."""
    model.eval()
    embeddings = []
    with torch.no_grad():
        for inputs, _ in loader:
            embeddings.append(model.encoder(inputs.to(device)).cpu())
            if sum(e.shape[0] for e in embeddings) >= num_prototypes:
                break
    chosen = torch.cat(embeddings)[:num_prototypes]
    with torch.no_grad():
        model.prototypes.copy_(chosen.to(device))
        nn.init.zeros_(model.fc.weight)
        nn.init.zeros_(model.fc.bias)


def train_stage2(model: DEPNNet, loader, device, epochs: int, lr: float,
                 weight_ce: float, weight_r1: float, weight_r2: float,
                 classes_per_superclass: int, max_batches: Optional[int]) -> None:
    """Train prototypes + classifier with the encoder frozen."""
    set_requires_grad(model.encoder, False)
    if model.decoder is not None:
        set_requires_grad(model.decoder, False)
    params = [model.prototypes] + list(model.fc.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)

    for epoch in range(epochs):
        model.train()
        totals = {"ce": 0.0, "r1": 0.0, "r2": 0.0, "total": 0.0}
        seen = 0
        for inputs, fine_labels in iter_batches(loader, max_batches):
            inputs = inputs.to(device)
            labels = coarse_labels(fine_labels, classes_per_superclass).to(device)
            optimizer.zero_grad()
            output = model(inputs)
            loss, parts = stage2_loss(output, labels, weight_ce, weight_r1, weight_r2)
            loss.backward()
            optimizer.step()
            totals["total"] += loss.item()
            for key in ("ce", "r1", "r2"):
                totals[key] += parts[key].item()
            seen += 1
        print(f"[stage 2] epoch {epoch + 1}/{epochs} loss: {totals['total'] / max(seen, 1):.4f} "
              f"(ce={totals['ce'] / max(seen, 1):.4f} r1={totals['r1'] / max(seen, 1):.4f} "
              f"r2={totals['r2'] / max(seen, 1):.4f})")

    set_requires_grad(model.encoder, True)
    if model.decoder is not None:
        set_requires_grad(model.decoder, True)


def finetune_classifier(model: DEPNNet, loader, device, epochs: int, lr: float,
                        classes_per_superclass: int, max_batches: Optional[int]) -> None:
    """Optional paper procedure: retrain only the output layer on CE loss
    after the prototype push (the paper reports no noticeable change)."""
    set_requires_grad(model.encoder, False)
    set_requires_grad(model.prototypes, False)
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        total_loss, seen = 0.0, 0
        for inputs, fine_labels in iter_batches(loader, max_batches):
            inputs = inputs.to(device)
            labels = coarse_labels(fine_labels, classes_per_superclass).to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(inputs).logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            seen += 1
        print(f"[fine-tune] epoch {epoch + 1}/{epochs} loss: {total_loss / max(seen, 1):.4f}")
    set_requires_grad(model.prototypes, True)
    set_requires_grad(model.encoder, True)


def push_prototypes(model: DEPNNet, loader, device):
    """Move each prototype onto its nearest training sample.

    Returns ``(prototype_inputs, prototype_fine_labels)`` on CPU; these
    are the explanation samples for the prototypes.
    """
    model.eval()
    num_prototypes = model.prototypes.shape[0]
    best_distances = torch.full((num_prototypes,), float("inf"))
    best_embeddings = torch.zeros_like(model.prototypes).cpu()
    best_inputs = None
    best_labels = torch.zeros(num_prototypes, dtype=torch.long)

    with torch.no_grad():
        for inputs, fine_labels in loader:
            embeddings = model.encoder(inputs.to(device))
            distances = torch.cdist(model.prototypes, embeddings).pow(2)  # (P, B)
            mins, indices = torch.min(distances, dim=1)
            mins = mins.cpu()
            indices = indices.cpu()
            improved = mins < best_distances
            if best_inputs is None:
                best_inputs = torch.zeros(
                    (num_prototypes, *inputs.shape[1:]), dtype=inputs.dtype)
            best_distances[improved] = mins[improved]
            best_embeddings[improved] = embeddings.cpu()[indices[improved]]
            best_inputs[improved] = inputs[indices[improved]]
            best_labels[improved] = fine_labels[indices[improved]]

    with torch.no_grad():
        model.prototypes.copy_(best_embeddings.to(device))
    return best_inputs, best_labels


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def fine_predictions(distances: torch.Tensor, predicted_coarse: torch.Tensor,
                     prototype_fine_labels: torch.Tensor,
                     prototype_coarse_labels: torch.Tensor) -> torch.Tensor:
    """Fine label of the nearest prototype sharing the predicted superclass."""
    same_class = prototype_coarse_labels.unsqueeze(0) == predicted_coarse.unsqueeze(1)
    masked = torch.where(same_class, distances, torch.full_like(distances, float("inf")))
    mins, selected = torch.min(masked, dim=1)
    # Fall back to the nearest prototype overall if a superclass has none.
    _, nearest = torch.min(distances, dim=1)
    selected = torch.where(torch.isfinite(mins), selected, nearest)
    return prototype_fine_labels[selected]


def evaluate(model: DEPNNet, loader, device, prototype_fine_labels, prototype_coarse_labels,
             classes_per_superclass: int, max_batches: Optional[int] = None) -> dict:
    """Coarse (network) and fine (nearest same-class prototype) accuracy."""
    model.eval()
    proto_fine = prototype_fine_labels.to(device)
    proto_coarse = prototype_coarse_labels.to(device)
    coarse_correct = fine_correct = total = 0
    with torch.no_grad():
        for inputs, fine_labels in iter_batches(loader, max_batches):
            inputs, fine_labels = inputs.to(device), fine_labels.to(device)
            output = model(inputs)
            predicted_coarse = torch.argmax(output.logits, dim=1)
            predicted_fine = fine_predictions(
                output.distances, predicted_coarse, proto_fine, proto_coarse)
            coarse_true = coarse_labels(fine_labels, classes_per_superclass)
            coarse_correct += (predicted_coarse == coarse_true).sum().item()
            fine_correct += (predicted_fine == fine_labels).sum().item()
            total += fine_labels.shape[0]
    return {"coarse": coarse_correct / total, "fine": fine_correct / total, "total": total}


def nn_evaluation(model: DEPNNet, train_loader, test_loader, device,
                  classes_per_superclass: int, train_chunk: int = 4096) -> dict:
    """Nearest-neighbour accuracy (C-NN / F-NN) of the learned embedding."""
    model.eval()
    embeddings, fine_labels = [], []
    with torch.no_grad():
        for inputs, labels in train_loader:
            embeddings.append(model.encoder(inputs.to(device)).cpu())
            fine_labels.append(labels)
    train_embeddings = torch.cat(embeddings)
    train_fine = torch.cat(fine_labels)
    train_coarse = coarse_labels(train_fine, classes_per_superclass)

    fine_correct = coarse_correct = total = 0
    with torch.no_grad():
        for inputs, fine_true in test_loader:
            test_embeddings = model.encoder(inputs.to(device)).cpu()
            best_distances = torch.full((test_embeddings.shape[0],), float("inf"))
            nearest = torch.zeros(test_embeddings.shape[0], dtype=torch.long)
            for start in range(0, train_embeddings.shape[0], train_chunk):
                chunk = train_embeddings[start:start + train_chunk]
                distances = torch.cdist(test_embeddings, chunk)
                mins, indices = torch.min(distances, dim=1)
                improved = mins < best_distances
                best_distances[improved] = mins[improved]
                nearest[improved] = indices[improved] + start
            fine_correct += (train_fine[nearest] == fine_true).sum().item()
            coarse_correct += (train_coarse[nearest]
                               == coarse_labels(fine_true, classes_per_superclass)).sum().item()
            total += fine_true.shape[0]
    return {"coarse_nn": coarse_correct / total, "fine_nn": fine_correct / total}


def save_prototype_grid(prototype_inputs: torch.Tensor, path: str) -> None:
    """Save prototype sample images (stored normalised to [-1, 1])."""
    images = ((prototype_inputs.float() + 1) / 2).clamp(0, 1)
    save_image(images, path, nrow=int(len(images) ** 0.5) or 1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="mnist")
    parser.add_argument("--data-dir", default="./data",
                        help="directory holding (or downloading) the dataset")
    parser.add_argument("--download", action="store_true",
                        help="download the dataset if it is not present")
    parser.add_argument("--mode", choices=["depn", "depn-a"], default="depn-a",
                        help="depn: MsDNN only; depn-a: MsDNN + autoencoder (DEPN-A)")
    parser.add_argument("--epochs-stage1", type=int, default=50,
                        help="stage-1 (MsDNN) epochs; paper Table 1 used 50")
    parser.add_argument("--epochs-stage2", type=int, default=30,
                        help="stage-2 (prototype) epochs; paper Table 1 used 30")
    parser.add_argument("--finetune-epochs", type=int, default=0,
                        help="optional classifier-only fine-tuning epochs after the push")
    parser.add_argument("--num-prototypes", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--sigma", type=float, default=0.128,
                        help="MsDNN sigma; paper found 0.128 best for MsDNN-AE on MNIST")
    parser.add_argument("--sigma-neg", type=float, default=None,
                        help="separate sigma for negative affinities (default: same as --sigma)")
    parser.add_argument("--ae-weight", type=float, default=1.0,
                        help="autoencoder loss weight in depn-a mode")
    parser.add_argument("--anchor-weight", type=float, default=0.0,
                        help="EXPERIMENTAL (not in the paper): weight of the "
                             "neighbourhood-anchor loss that penalises drift of "
                             "same-superclass neighbourhoods away from the "
                             "initial encoder's (0 disables it)")
    parser.add_argument("--anchor-sigma", type=float, default=None,
                        help="EXPERIMENTAL: sigma for the anchor (initial-embedding) "
                             "affinities (default: same as --sigma)")
    parser.add_argument("--weight-ce", type=float, default=10.0, help="stage-2 CE weight (paper)")
    parser.add_argument("--weight-r1", type=float, default=10.0, help="stage-2 r1 weight (paper)")
    parser.add_argument("--weight-r2", type=float, default=1.0, help="stage-2 r2 weight (paper)")
    parser.add_argument("--lr-stage1", type=float, default=1e-4)
    parser.add_argument("--lr-stage2", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-3)
    parser.add_argument("--activation", choices=["relu", "leakyrelu"], default="relu",
                        help="backbone activation (paper: relu)")
    parser.add_argument("--legacy-sigmoid-output", action="store_true",
                        help="apply sigmoid to the logits before the CE loss, "
                             "matching the original research scripts (not the paper)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-batches-per-epoch", type=int, default=None,
                        help="limit batches per epoch (for short smoke runs)")
    parser.add_argument("--skip-eval", action="store_true", help="skip test-set evaluation")
    parser.add_argument("--nn-eval", action="store_true",
                        help="also compute C-NN/F-NN embedding accuracy (slower)")
    parser.add_argument("--save-prototypes", default=None,
                        help="path to save a grid image of the prototype samples")
    parser.add_argument("--checkpoint", default=None,
                        help="path to save the trained model + prototype samples")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    spec = DATASETS[args.dataset]
    num_superclasses = spec.num_fine_classes // spec.classes_per_superclass

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"device: {device}")

    train_loader, valid_loader, test_loader = build_loaders(
        spec, args.data_dir, args.batch_size, args.download, args.seed, args.num_workers
    )

    encoder = Encoder(spec.in_channels, activation=args.activation)
    decoder = Decoder(spec.in_channels, embedding_hw=encoder.embedding_shape[1:],
                      activation=args.activation)
    model = DEPNNet(
        encoder, decoder,
        num_prototypes=args.num_prototypes,
        num_superclasses=num_superclasses,
        sigmoid_output=args.legacy_sigmoid_output,
    ).to(device)

    ae_weight = args.ae_weight if args.mode == "depn-a" else 0.0
    if args.epochs_stage1 > 0:
        train_stage1(model, train_loader, device, args.epochs_stage1, args.lr_stage1,
                     args.sigma, args.sigma_neg, ae_weight,
                     spec.classes_per_superclass, args.max_batches_per_epoch,
                     anchor_weight=args.anchor_weight, anchor_sigma=args.anchor_sigma)

    initialise_prototypes(model, train_loader, device, args.num_prototypes)
    if args.epochs_stage2 > 0:
        train_stage2(model, train_loader, device, args.epochs_stage2, args.lr_stage2,
                     args.weight_ce, args.weight_r1, args.weight_r2,
                     spec.classes_per_superclass, args.max_batches_per_epoch)

    prototype_inputs, prototype_fine = push_prototypes(model, train_loader, device)
    prototype_coarse = coarse_labels(prototype_fine, spec.classes_per_superclass)
    print(f"prototype push done; prototype fine labels: {prototype_fine.tolist()}")

    if args.finetune_epochs > 0:
        finetune_classifier(model, train_loader, device, args.finetune_epochs,
                            args.lr_finetune, spec.classes_per_superclass,
                            args.max_batches_per_epoch)

    if args.save_prototypes:
        save_prototype_grid(prototype_inputs, args.save_prototypes)
        print(f"saved prototype grid to {args.save_prototypes}")

    if args.checkpoint:
        torch.save({
            "state_dict": model.state_dict(),
            "prototype_inputs": prototype_inputs,
            "prototype_fine_labels": prototype_fine,
            "args": vars(args),
        }, args.checkpoint)
        print(f"saved checkpoint to {args.checkpoint}")

    if not args.skip_eval:
        metrics = evaluate(model, test_loader, device, prototype_fine, prototype_coarse,
                           spec.classes_per_superclass,
                           max_batches=args.max_batches_per_epoch)
        print(f"test ({metrics['total']} images): coarse={metrics['coarse']:.2%} "
              f"fine={metrics['fine']:.2%}")
        valid_metrics = evaluate(model, valid_loader, device, prototype_fine, prototype_coarse,
                                 spec.classes_per_superclass,
                                 max_batches=args.max_batches_per_epoch)
        print(f"valid ({valid_metrics['total']} images): coarse={valid_metrics['coarse']:.2%} "
              f"fine={valid_metrics['fine']:.2%}")
        if args.nn_eval:
            nn_metrics = nn_evaluation(model, train_loader, test_loader, device,
                                       spec.classes_per_superclass)
            print(f"embedding NN on test: C-NN={nn_metrics['coarse_nn']:.2%} "
                  f"F-NN={nn_metrics['fine_nn']:.2%}")


if __name__ == "__main__":
    main()
