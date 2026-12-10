
from src.datasets.kiba_dataset import KIBADataset
from src.datasets.davis_dataset import DAVISDataset

DATASET_MAPPING = {"KIBA": KIBADataset, "DAVIS": DAVISDataset, "Davis": DAVISDataset}


def get_dataset(dataset_name, harmonize_affinities_mode=None, *args, **kwargs):
    normalized = str(dataset_name).strip().lower()
    if normalized == "kiba":
        return KIBADataset(*args, harmonize_affinities_mode=harmonize_affinities_mode, **kwargs)
    if normalized == "davis":
        return DAVISDataset(*args, harmonize_affinities_mode=harmonize_affinities_mode, **kwargs)
    raise ValueError(f"Unsupported dataset {dataset_name!r}; use KIBA or DAVIS.")

# --------------------------------------------------------------------------- #
# Dataset dispatch based on configs.dataset_configs.dataset_name
# --------------------------------------------------------------------------- #
_DATASET_NAME_PATHS = (
    ("dataset_configs", "dataset_name"),
    ("dataset_configs", "name"),
    ("dataset_configs", "dataset"),
    ("data_configs",    "dataset_name"),
    ("data_configs",    "name"),
    ("dataset_name",),  # top-level fallback
)


def _get_dataset_name(configs) -> str:
    """Best-effort lookup of the dataset name across the common config layouts.
    Raises a clear error listing the paths it tried if nothing is found."""
    for path in _DATASET_NAME_PATHS:
        obj = configs
        try:
            for attr in path:
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if obj is not None:
            return str(obj).strip().lower()
    tried = ", ".join(".".join(p) for p in _DATASET_NAME_PATHS)
    raise ValueError(
        f"Could not find a dataset name in `configs`. Tried: {tried}. "
        f"Add e.g. `dataset_name: kiba` under dataset_configs in your YAML."
    )


def build_dataset_from_config(configs):
    """Return the dataset object appropriate for the config's dataset_name.

    Both classes are expected to expose:
        get_split(method=..., frac=[...], seed=...) -> {"train": df, "valid": df, "test": df}

    Imports are done lazily so an unused dataset class (e.g. DAVISDataset when
    you only ever run KIBA) doesn't need to be importable in every environment.
    """
    name = _get_dataset_name(configs)

    if name in ("kiba",):
        from src.datasets.kiba_dataset import KIBADataset
        return KIBADataset()

    if name in ("davis", "davis_dataset"):
        from src.datasets.davis_dataset import DAVISDataset

        csv_path = None
        for path in (("dataset_configs", "csv_path"),
                     ("dataset_configs", "path"),
                     ("data_configs",    "csv_path")):
            obj = configs
            try:
                for attr in path:
                    obj = getattr(obj, attr)
                csv_path = obj
                break
            except AttributeError:
                continue
        return DAVISDataset(csv_path=csv_path) if csv_path else DAVISDataset()

    raise ValueError(
        f"Unsupported dataset_name={name!r}. Expected one of: "
        f"kiba, davis."
    )