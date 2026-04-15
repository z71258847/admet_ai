"""Data utilities for the OpenVINO inference path.

Provides featurization and batching functions that bypass the PyTorch DataLoader / Lightning Trainer,
reusing Chemprop's MolGraph and BatchMolGraph directly.
"""

from typing import Iterator

from chemprop.data.collate import BatchMolGraph
from chemprop.data.molgraph import MolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from rdkit import Chem


_DEFAULT_FEATURIZER = SimpleMoleculeMolGraphFeaturizer()


def smiles_to_molgraph(mol: Chem.Mol) -> MolGraph:
    """Convert a single RDKit Mol to a Chemprop MolGraph.

    :param mol: An RDKit molecule.
    :return: A MolGraph containing atom/bond features and graph topology.
    """
    return _DEFAULT_FEATURIZER(mol)


def smiles_to_molgraphs(mols: list[Chem.Mol]) -> list[MolGraph]:
    """Convert a list of RDKit Mols to Chemprop MolGraphs.

    :param mols: A list of RDKit molecules.
    :return: A list of MolGraph objects.
    """
    return [smiles_to_molgraph(mol) for mol in mols]


def batch_molgraphs(molgraphs: list[MolGraph]) -> BatchMolGraph:
    """Collate a list of MolGraphs into a single BatchMolGraph.

    :param molgraphs: A list of MolGraph objects.
    :return: A BatchMolGraph containing the batched tensors.
    """
    return BatchMolGraph(molgraphs)


def create_batches(items: list, batch_size: int) -> Iterator[list]:
    """Yield successive batches from a list.

    :param items: The list to split into batches.
    :param batch_size: The maximum number of items per batch.
    :return: An iterator of list batches.
    """
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]
