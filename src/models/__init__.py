from .balm import BALM
from .DeepDTA import DeepDTAModel
from .TSEDTA import TSEDTAModel
from .graphdta_gat_gcn import GraphDTAGAT_GCNModel
from .PMHGTDTA.PMHGT import PMHGTModel
from .glosnet import GLoSNeTModel

ARCHITECTURE_MODEL_REGISTRY = {
    "glosnet": GLoSNeTModel,
    "balm": BALM,
    "deepdta": DeepDTAModel,
    "tsedta": TSEDTAModel,
    "graphdta_gat_gcn": GraphDTAGAT_GCNModel,
    "pmhgt": PMHGTModel,
}

GLOSNET_VARIANTS = {"glosnet"}

def create_model(model_configs, protein_embedding_size=None, drug_embedding_size=None, protein_model=None, drug_model=None):
    variant = model_configs.architecture_variant.value
    model_cls = ARCHITECTURE_MODEL_REGISTRY.get(variant)
    if model_cls is None:
        raise ValueError(f"Unsupported architecture variant: {variant!r}. Valid options: {list(ARCHITECTURE_MODEL_REGISTRY)}")
    return model_cls(model_configs, protein_embedding_size=protein_embedding_size, drug_embedding_size=drug_embedding_size, protein_model=protein_model, drug_model=drug_model)
