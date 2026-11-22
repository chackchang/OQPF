"""Unit tests for label filtering and union grouping.

Torch is imported lazily so the tests can be collected in a CPU-only checkout
before the training environment is installed.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from oqpf.grouping import build_patch_masks, height_bead_mask  # noqa: E402


def test_patch_masks_union():
    label = torch.zeros(1, 224, 224, dtype=torch.long)
    label[0, 10:40, 20:60] = 1     # bead
    label[0, 50:60, 20:40] = 2     # defect

    masks = build_patch_masks(
        label=label, image_size=224, grid=28, mode="train"
    )
    assert masks["img_mask_224"].shape == (1, 1, 224, 224)
    assert masks["union_patch"].shape == (1, 1, 28, 28)
    assert masks["union_mask_224"].squeeze(1).equal(label >= 1)
    assert masks["union_patch"].any()
    assert bool(masks["union_patch"][0, 0, 2, 3])
    # patches far away from the annotation stay empty
    assert not bool(masks["union_patch"][0, 0, 27, 27])


def test_union_keeps_a_patch_selected_by_one_modality():
    img = torch.zeros(1, 224, 224, dtype=torch.bool)
    pt = torch.zeros(1, 224, 224, dtype=torch.bool)
    img[0, 0:32, 0:32] = True
    pt[0, 100:132, 100:132] = True

    masks = build_patch_masks(
        img_ann=img, pt_ann=pt, image_size=224, grid=28, mode="infer"
    )
    # both regions survive in the union
    assert bool(masks["union_patch"][0, 0, 0, 0])
    assert bool(masks["union_patch"][0, 0, 14, 14])
    # each modality keeps its own mask
    assert bool(masks["img_patch"][0, 0, 0, 0])
    assert not bool(masks["img_patch"][0, 0, 14, 14])


def test_height_bead_mask_finds_a_bump():
    h = w = 32
    pc = torch.zeros(1, 3, h, w)
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    pc[0, 0] = xs * 0.5
    pc[0, 1] = ys * 0.5
    pc[0, 2] = 0.0
    # a raised bead-like bump
    pc[0, 2, 10:16, 12:20] = 5.0

    mask = height_bead_mask(pc, height_thresh=1.5, plane_thresh=0.3)
    assert mask.shape == (1, 1, h, w)
    assert bool(mask[0, 0, 12:14, 14:18].any())
    assert not bool(mask[0, 0, 0:4, 0:4].any())
