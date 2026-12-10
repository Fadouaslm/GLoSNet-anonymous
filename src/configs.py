from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, validator
from typing import List, Optional, Union

class FineTuningType(str, Enum):
    """
    baseline: Only for baseline model (Concatenated Embedding + linear projection)
    projection: Common fine tuning technique: only tuning Linear projection
    """

    baseline = "baseline"
    projection = "projection"
    lora = "lora"
    lokr = "lokr"
    loha = "loha"
    ia3 = "ia3"


class ArchitectureVariant(str, Enum):
    balm = "balm"
    glosnet = "glosnet"
    DeepDTAModel = "deepdta"
    TSEDTAModel = "tsedta"
    GraphDTAGAT_GCNModel = "graphdta_gat_gcn"

    PMHGTModel = "pmhgt"




class ModelHyperparameters(BaseModel):
    learning_rate: float = 0.001
    protein_max_seq_len: int = 1024
    drug_max_seq_len: int = 512
    warmup_steps_ratio: float = 0.06
    gradient_accumulation_steps: int = 32
    projected_size: int = 256
    projected_dropout: float = 0.5
    relu_before_cosine: bool = False
    init_noise_sigma: float = 1
    sigma_lr: float = 0.01
    film_tau: float = 1.0
    final_prediction_dropout: float = 0.1
    protein_patch_window: int = 5
    ligand_patch_window: int = 5
    interaction_dim: int = 64
    top_k_patches: int = 16
    local_hidden_size: int = 128
    fusion_hidden_size: int = 256
    fusion_type: str = "gated"
    use_global_branch: bool = True
    normalize_labels: bool = False
    patch_radius: float = 8.0
    top_k: int = 32
    dropout: float = 0.1
    use_precomputed_protein_embeddings: bool = False
    structural_matrix_dir: str = "matrices"
    # --- GCPStructNet ablations ---
    ablation_fixed_matrix:         bool = False
    ablation_fixed_matrix_pattern: str  = "sequential"   # "sequential" | "uniform" | "identity"
    ablation_no_topk:              bool = False
    ablation_fixed_radius:         bool = False
    # -- TSEDTA --------------------------------------------------------------
    tsedta_d_model: int = 128
    tsedta_d_ff: int = 512
    tsedta_d_k: int = 32
    tsedta_d_v: int = 32
    tsedta_n_layers: int = 1
    tsedta_n_heads: int = 4
    tsedta_dropout: float = 0.1
    tsedta_drug_vocab_size: Optional[int] = None
    tsedta_protein_vocab_size: Optional[int] = None
    # Drug structure branch. drug_encoder_type also selects the atom
    # featurisation ('graphmvp' -> OGB features, 'molebert' -> pretrain-gnns
    # features) -- the two are NOT interchangeable, so this is one switch
    # rather than two independent settings that could be set inconsistently.
    drug_encoder_type: str = "graphmvp"
    drug_gnn_checkpoint: Optional[str] = None
    drug_gnn_emb_dim: int = 300
    drug_gnn_num_layer: int = 5
    drug_gnn_jk: str = "last"
    drug_gnn_dropout: float = 0.1
    max_drug_nodes: int = 40  # 40 for Davis, 36 for KIBA (upstream featuriser)

    # Target structure branch (GVP-GNN over pocket graphs).
    pocket_pickles: Optional[List[str]] = None
    pocket_dir: Optional[str] = None
    pocket_index_path: Optional[str] = None
    pocket_sequence_to_id: Optional[Union[dict, str]] = None
    pocket_id_map_csv: Optional[str] = None
    pocket_id_map_sequence_column: str = "Target"
    pocket_id_map_id_column: str = "target_key"
    top_k_pockets: int = 1
    max_pocket_len: int = 300
    drop_incomplete_residues: bool = False
    gvp_node_h_scalar: int = 512
    gvp_node_h_vector: int = 16
    gvp_num_layers: int = 3
    gvp_dropout: float = 0.1

    # --- PMHGT-DTA ---
    pmhgt_hidden_dim: int = 256
    pmhgt_lstm_dim: int = 128
    pmhgt_embed_dim: int = 256
    pmhgt_n_heads: int = 8
    pmhgt_seq_cross_heads: int = 4
    pmhgt_bilstm_layers: int = 2
    pmhgt_dropout: float = 0.2
    pmhgt_sge_groups_d: int = 32  # MUST divide pmhgt_lstm_dim
    pmhgt_sge_groups_p: int = 32
    pmhgt_drug_vocab_size: int = 50265
    pmhgt_protein_vocab_size: int = 33
    pmhgt_drug_supernodes: int = 200
    pmhgt_protein_supernodes: int = 2000
    pmhgt_hgt_heads: int = 8
    pmhgt_unimol_embedding_dir: str = "precomputed_embeddings/unimol"
    pmhgt_distance_matrix_dir: Optional[str] = None  # required at runtime
    pmhgt_embedding_dir: Optional[str] = None
    pmhgt_contact_threshold: float = 8.0
    pmhgt_add_sequential_edges: bool = True

    # DeepDTA and GraphDTA benchmark settings.
    charsmiset_size: int = 64
    charseqset_size: int = 25
    embedding_dim: int = 128
    num_filters: int = 32
    smi_window_lengths: int = 4
    seq_window_lengths: int = 8
    graphdta_num_atom_features: int = 78
    graphdta_embed_dim: int = 128
    graphdta_n_filters: int = 32
    graphdta_dropout: float = 0.2
    graphdta_pool_len: int = 121
    graphdta_drug_graph_dir: Optional[str] = None

    @validator(
        "protein_patch_window",
        "ligand_patch_window",
        "top_k_patches",
        "top_k",
    )
    def positive_integer(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be greater than zero")
        return value

    @validator("patch_radius")
    def patch_radius_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("must be greater than zero")
        return value

    @validator("dropout")
    def dropout_probability(cls, value: float) -> float:
        if value < 0 or value >= 1:
            raise ValueError("must be in [0, 1)")
        return value

    @validator("fusion_type")
    def supported_fusion_type(cls, value: str) -> str:
        if value not in {"gated", "learned", "average", "none"}:
            raise ValueError("must be one of: gated, learned, average, none")
        return value

    @validator("interaction_dim")
    def interaction_dim_range(cls, value: int) -> int:
        if value < 32 or value > 128:
            raise ValueError("must be between 32 and 128")
        return value

    @validator("local_hidden_size")
    def local_hidden_size_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be greater than zero")
        return value

    @validator("drug_encoder_type")
    def supported_drug_encoder_type(cls, value: str) -> str:
        if value not in {"graphmvp", "molebert"}:
            raise ValueError("must be one of: graphmvp, molebert")
        return value

    @validator("top_k_pockets")
    def top_k_pockets_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be greater than zero")
        return value


class ModelConfigs(BaseModel):
    protein_model_name_or_path: str
    drug_model_name_or_path: str
    checkpoint_path: Optional[str] = None
    architecture_variant: ArchitectureVariant = ArchitectureVariant.balm
    model_hyperparameters: ModelHyperparameters
    protein_fine_tuning_type: Optional[FineTuningType]
    drug_fine_tuning_type: Optional[FineTuningType]
    protein_peft_hyperparameters: Optional[dict]
    drug_peft_hyperparameters: Optional[dict]
    loss_function: str
    matrix_dir: str = "matrices"


class DatasetConfigs(BaseModel):
    dataset_name: str
    harmonize_affinities_mode: Optional[str]
    split_method: str = "random"
    train_ratio: Optional[float] = None


class TrainingConfigs(BaseModel):
    random_seed: int = 1234
    device: int = 0
    epochs: int = 1
    batch_size: int = 4
    patience: int = 100
    min_delta: float = 0.005
    outputs_dir: str = "outputs"
    resume_from_checkpoint: Optional[str] = None
    save_last_checkpoint: bool = True
    subset_frac: float = 1.0  # 1.0 = full data
    run_final_test: bool = True  # False = skip test evaluation


class Configs(BaseModel):
    model_configs: ModelConfigs
    dataset_configs: DatasetConfigs
    training_configs: TrainingConfigs
