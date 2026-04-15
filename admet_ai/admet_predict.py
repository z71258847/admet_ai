"""Make predictions on a dataset using Chemprop models trained on TDC ADMET data."""

from pathlib import Path

import pandas as pd
from tap import tapify

from admet_ai import ADMETModel
from admet_ai.constants import DEFAULT_DRUGBANK_PATH, DEFAULT_MODELS_DIR
from admet_ai.utils import load_and_preprocess_data


def admet_predict(
    data_path: Path,
    models_dir: Path = DEFAULT_MODELS_DIR,
    save_path: Path | None = None,
    include_physchem: bool = True,
    drugbank_path: Path | None = DEFAULT_DRUGBANK_PATH,
    atc_code: str | None = None,
    smiles_column: str = "smiles",
    num_workers: int | None = None,
    backend: str = "pytorch",
    ov_device: str = "GPU",
    ov_models_dir: Path | None = None,
    ov_batch_size: int = 64,
) -> None:
    """Make predictions on a dataset using Chemprop models trained on TDC ADMET data.

    :param data_path: Path to a CSV file containing a dataset of molecules.
    :param models_dir: Path to a directory containing subdirectories, each of which contains an ensemble
                       of Chemprop models.
    :param save_path: Path to a CSV file where predictions will be saved. If None, defaults to data_path.
    :param include_physchem: Whether to include physicochemical properties in the predictions.
    :param drugbank_path: Path to a CSV file containing DrugBank approved molecules
                          with ADMET predictions and ATC codes.
    :param atc_code: The ATC code to filter the DrugBank reference set by.
                     If None, the entire DrugBank reference set will be used.
    :param smiles_column: Name of the column containing SMILES strings.
    :param num_workers: Number of workers for the data loader. Zero workers (i.e., sequential data loading)
                        may be faster if not using a GPU, while multiple workers (e.g., 8) are faster with a GPU.
                        If None, defaults to 0 if no GPU is available and 8 if a GPU is available.
    :param backend: Inference backend — ``"pytorch"`` (default) or ``"openvino"``.
    :param ov_device: OpenVINO device string (``"GPU"``, ``"CPU"``, ``"AUTO"``).
    :param ov_models_dir: Path to directory containing OpenVINO IR models.
    :param ov_batch_size: Batch size for OpenVINO inference.
    """
    # Option for no drugbank
    if str(drugbank_path).lower() == "none":
        drugbank_path = None

    # Load and preprocess data
    data = load_and_preprocess_data(data_path=data_path, smiles_column=smiles_column)

    # Build ADMETModel
    model = ADMETModel(
        models_dir=models_dir,
        include_physchem=include_physchem,
        drugbank_path=drugbank_path,
        atc_code=atc_code,
        num_workers=num_workers,
        backend=backend,
        ov_device=ov_device,
        ov_models_dir=ov_models_dir,
        ov_batch_size=ov_batch_size,
    )

    # Make predictions
    preds = model.predict(smiles=list(data.index))

    # Merge data and preds
    data_with_preds = pd.concat((data, preds), axis=1)

    # Save predictions
    if save_path is None:
        save_path = data_path

    save_path.parent.mkdir(parents=True, exist_ok=True)
    data_with_preds.to_csv(save_path, index_label=smiles_column)


def admet_predict_command_line() -> None:
    """Run admet_predict from the command line."""
    tapify(admet_predict)
