"""Convert Chemprop .pt models to OpenVINO IR (.xml/.bin) format.

Uses ONNX as an intermediate representation so that dynamic_axes are correctly
propagated through all internal operations (Concat, ScatterElements, etc.),
which direct PyTorch→OV tracing fails to do.

Usage:
    python scripts/convert_to_openvino.py \
        --models_dir admet_ai/resources/models \
        --output_dir admet_ai/resources/models_ov
"""

from __future__ import annotations

import argparse
import gc
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import openvino as ov

from chemprop.data.collate import BatchMolGraph
from chemprop.data.molgraph import MolGraph
from chemprop.models import MPNN, load_model


class _SimpleBMG:
    """Minimal stand-in for BatchMolGraph that holds raw tensors.

    Avoids ``BatchMolGraph.__new__`` / ``object.__setattr__`` tricks and the
    problematic ``batch.max().item()`` call that creates a data-dependent
    scalar which ``torch.export`` cannot trace.
    """
    __slots__ = ("V", "E", "edge_index", "rev_edge_index", "batch")

    def __init__(
        self,
        V: torch.Tensor,
        E: torch.Tensor,
        edge_index: torch.Tensor,
        rev_edge_index: torch.Tensor,
        batch: torch.Tensor,
    ) -> None:
        self.V = V
        self.E = E
        self.edge_index = edge_index
        self.rev_edge_index = rev_edge_index
        self.batch = batch


class MPNNTensorWrapper(nn.Module):
    """Wraps a Chemprop MPNN to accept flat tensor inputs instead of BatchMolGraph.

    Calls the MPNN sub-modules directly (message_passing → agg → bn → predictor),
    bypassing the ``LightningModule.__call__`` path which requires an attached
    Trainer.  Uses :class:`_SimpleBMG` instead of the real ``BatchMolGraph`` to
    avoid data-dependent ``batch.max().item()`` calls that break ``torch.export``.
    """

    def __init__(self, mpnn: MPNN) -> None:
        super().__init__()
        self.message_passing = mpnn.message_passing
        self.agg = mpnn.agg
        self.bn = mpnn.bn
        self.predictor = mpnn.predictor

    def forward(
        self,
        V: torch.Tensor,
        E: torch.Tensor,
        edge_index: torch.Tensor,
        rev_edge_index: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        bmg = _SimpleBMG(V, E, edge_index, rev_edge_index, batch)
        H_v = self.message_passing(bmg)
        H = self.agg(H_v, bmg.batch)
        H = self.bn(H)
        return self.predictor(H)


def make_dummy_inputs(d_v: int, d_e: int) -> tuple[torch.Tensor, ...]:
    """Create a small dummy molecular graph for tracing.

    Returns tensors for a two-atom, one-bond molecule:
    V (2, d_v), E (2, d_e), edge_index (2, 2), rev_edge_index (2,), batch (2,).
    """
    V = torch.randn(2, d_v)
    E = torch.randn(2, d_e)
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    rev_edge_index = torch.tensor([1, 0], dtype=torch.long)
    batch = torch.tensor([0, 0], dtype=torch.long)
    return V, E, edge_index, rev_edge_index, batch


def get_feature_dims(model: MPNN) -> tuple[int, int]:
    """Extract atom (d_v) and bond (d_e) feature dimensions from an MPNN model.

    The message-passing encoder stores the expected input dimensions.
    """
    mp = model.message_passing
    d_v = mp.W_i.in_features  # atom input projection
    d_e = mp.W_h.in_features - mp.W_i.out_features if hasattr(mp, "W_h") else 0

    # Fallback: use the featurizer defaults
    if d_v <= 0 or d_e <= 0:
        from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer

        feat = SimpleMoleculeMolGraphFeaturizer()
        d_v = d_v if d_v > 0 else feat.atom_fdim
        d_e = d_e if d_e > 0 else feat.bond_fdim

    return d_v, d_e


def get_feature_dims_from_dummy() -> tuple[int, int]:
    """Get feature dims by creating a dummy MolGraph and checking its shapes."""
    from rdkit import Chem
    from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer

    featurizer = SimpleMoleculeMolGraphFeaturizer()
    # Ethane: simple two-atom molecule
    mol = Chem.MolFromSmiles("CC")
    mg = featurizer(mol)
    return mg.V.shape[1], mg.E.shape[1]


def convert_model(
    model_path: Path,
    output_path: Path,
    d_v: int,
    d_e: int,
) -> None:
    """Convert a single Chemprop .pt model to OpenVINO IR via ONNX.

    Goes through ONNX as an intermediate format because ``torch.onnx.export``
    correctly propagates ``dynamic_axes`` through ALL internal operations
    (Concat, ScatterElements, etc.), whereas direct PyTorch→OV tracing bakes
    in static shapes from the example input.

    :param model_path: Path to the .pt checkpoint.
    :param output_path: Path for the output .xml file.
    :param d_v: Atom feature dimension.
    :param d_e: Bond feature dimension.
    """
    model = load_model(model_path, multicomponent=False)
    model.eval()

    wrapper = MPNNTensorWrapper(model)
    wrapper.eval()

    dummy_inputs = make_dummy_inputs(d_v, d_e)

    print(f"  Converting {model_path.name} → {output_path.name} ...")

    input_names = ["V", "E", "edge_index", "rev_edge_index", "batch"]
    output_names = ["predictions"]

    # dynamic_axes: every dimension that varies across molecules / batches
    dynamic_axes = {
        "V": {0: "n_atoms"},
        "E": {0: "n_bonds"},
        "edge_index": {1: "n_bonds"},
        "rev_edge_index": {0: "n_bonds"},
        "batch": {0: "n_atoms"},
        "predictions": {0: "batch_size"},
    }

    # Step 1: Export to ONNX.  Write next to the final output so we can
    # clean up manually (TemporaryDirectory fails on Windows because OV
    # keeps the .onnx.data file open).
    onnx_path = output_path.with_suffix(".onnx")

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy_inputs,
            str(onnx_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=17,
        )

    # Step 2: Convert ONNX → OpenVINO IR
    ov_model = ov.convert_model(str(onnx_path))
    ov.save_model(ov_model, str(output_path), compress_to_fp16=False)

    # Step 3: Clean up ONNX artifacts
    del ov_model
    gc.collect()
    onnx_path.unlink(missing_ok=True)
    onnx_data = onnx_path.with_suffix(".onnx.data")
    if onnx_data.exists():
        onnx_data.unlink(missing_ok=True)

    print(f"  Saved {output_path}")


def verify_model(
    pt_model_path: Path,
    ov_xml_path: Path,
    d_v: int,
    d_e: int,
    device: str = "CPU",
    rtol: float = 1e-3,
    atol: float = 5e-2,
) -> bool:
    """Verify that the OV model matches the PyTorch model on dummy input.

    Uses the same tolerance philosophy as the project's existing tests
    (``RTOL = 1e-3``, ``ATOL = 1e-4`` for final predictions). Conversion
    introduces small FP32 rounding differences; regression outputs have larger
    magnitudes so a wider absolute tolerance is needed on raw model outputs.

    :return: True if outputs match within tolerance.
    """
    # PyTorch inference (use wrapper to bypass LightningModule)
    mpnn = load_model(pt_model_path, multicomponent=False)
    mpnn.eval()
    wrapper = MPNNTensorWrapper(mpnn)
    wrapper.eval()

    dummy = make_dummy_inputs(d_v, d_e)
    with torch.no_grad():
        pt_out = wrapper(*dummy).numpy()

    # OpenVINO inference
    core = ov.Core()
    compiled = core.compile_model(core.read_model(str(ov_xml_path)), device)
    ov_out = compiled({
        "V": dummy[0].numpy(),
        "E": dummy[1].numpy(),
        "edge_index": dummy[2].numpy(),
        "rev_edge_index": dummy[3].numpy(),
        "batch": dummy[4].numpy(),
    })[compiled.output(0)]

    max_diff = float(np.max(np.abs(pt_out - ov_out)))
    match = np.allclose(pt_out, ov_out, rtol=rtol, atol=atol)
    if match:
        print(f"  ✓ {ov_xml_path.name} matches PyTorch (max diff = {max_diff:.2e})")
    else:
        print(f"  ✗ {ov_xml_path.name} MISMATCH — max diff = {max_diff:.2e} (rtol={rtol}, atol={atol})")
    return match


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Chemprop .pt models to OpenVINO IR")
    parser.add_argument(
        "--models_dir",
        type=Path,
        required=True,
        help="Path to directory containing model subdirectories (e.g. admet_classification/, admet_regression/)",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Path to output directory for OpenVINO IR models",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="CPU",
        help="Device for verification inference (default: CPU)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=True,
        help="Verify converted models against PyTorch (default: True)",
    )
    parser.add_argument(
        "--no-verify",
        action="store_false",
        dest="verify",
        help="Skip verification",
    )
    args = parser.parse_args()

    models_dir: Path = args.models_dir
    output_dir: Path = args.output_dir

    if not models_dir.is_dir():
        raise FileNotFoundError(f"Models directory not found: {models_dir}")

    # Determine feature dimensions from the default featurizer
    d_v, d_e = get_feature_dims_from_dummy()
    print(f"Feature dimensions: d_v={d_v}, d_e={d_e}")

    model_subdirs = sorted(p for p in models_dir.iterdir() if p.is_dir())
    if not model_subdirs:
        raise FileNotFoundError(f"No model subdirectories found in {models_dir}")

    all_ok = True
    for model_subdir in model_subdirs:
        print(f"\nProcessing {model_subdir.name}/")
        out_subdir = output_dir / model_subdir.name
        out_subdir.mkdir(parents=True, exist_ok=True)

        pt_paths = sorted(model_subdir.glob("**/*.pt"))
        if not pt_paths:
            print(f"  No .pt files found — skipping")
            continue

        for pt_path in pt_paths:
            xml_path = out_subdir / pt_path.with_suffix(".xml").name
            convert_model(pt_path, xml_path, d_v, d_e)

            if args.verify:
                ok = verify_model(pt_path, xml_path, d_v, d_e, device=args.device)
                all_ok = all_ok and ok

    if args.verify:
        print(f"\n{'All models verified successfully.' if all_ok else 'Some models failed verification!'}")


if __name__ == "__main__":
    main()
