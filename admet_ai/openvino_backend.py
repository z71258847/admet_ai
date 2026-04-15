"""OpenVINO inference backend for ADMET-AI.

Loads compiled OpenVINO IR models and runs inference using numpy tensors,
bypassing the PyTorch Lightning Trainer.
"""

from pathlib import Path

import numpy as np

try:
    import openvino as ov
except ImportError:
    ov = None

from chemprop.data.collate import BatchMolGraph


def _check_openvino_available() -> None:
    """Raise an ImportError if OpenVINO is not installed."""
    if ov is None:
        raise ImportError(
            "OpenVINO is required for the openvino backend. "
            "Install it with: pip install admet_ai[openvino]"
        )


class OpenVINOModelEnsemble:
    """An ensemble of OpenVINO IR models for ADMET inference.

    Loads all ``.xml`` models from a directory, compiles them for the
    specified device, and averages their predictions.
    """

    def __init__(self, model_dir: Path, device: str = "GPU") -> None:
        """Initialize the OpenVINO model ensemble.

        :param model_dir: Path to a directory containing ``.xml`` / ``.bin`` OpenVINO IR model pairs.
        :param device: OpenVINO device string (``"GPU"``, ``"CPU"``, ``"AUTO"``).
        """
        _check_openvino_available()

        core = ov.Core()
        self.compiled_models: list[ov.CompiledModel] = []

        xml_paths = sorted(model_dir.glob("*.xml"))
        if not xml_paths:
            raise FileNotFoundError(f"No .xml OpenVINO IR models found in {model_dir}")

        for xml_path in xml_paths:
            model = core.read_model(xml_path)
            compiled = core.compile_model(model, device)
            self.compiled_models.append(compiled)

    @property
    def num_models(self) -> int:
        """Return the number of models in the ensemble."""
        return len(self.compiled_models)

    def predict(self, bmg: BatchMolGraph) -> np.ndarray:
        """Run ensemble inference on a BatchMolGraph.

        :param bmg: A Chemprop BatchMolGraph with tensors V, E, edge_index, rev_edge_index, batch.
        :return: Averaged predictions as a numpy array of shape ``(batch_size, n_tasks)``.
        """
        inputs = {
            "V": bmg.V.numpy(),
            "E": bmg.E.numpy(),
            "edge_index": bmg.edge_index.numpy(),
            "rev_edge_index": bmg.rev_edge_index.numpy(),
            "batch": bmg.batch.numpy(),
        }

        preds = []
        for compiled_model in self.compiled_models:
            result = compiled_model(inputs)
            # The model has a single output tensor of shape (batch_size, n_tasks)
            output = result[compiled_model.output(0)]
            preds.append(output)

        return np.mean(preds, axis=0)
