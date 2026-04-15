"""Import all submodules of admet_ai."""

__version__ = "2.0.1"

from admet_ai.admet_model import ADMETModel
from admet_ai.admet_predict import admet_predict
from admet_ai.openvino_backend import OpenVINOModelEnsemble

__all__ = ["ADMETModel", "OpenVINOModelEnsemble", "admet_predict", "__version__"]
