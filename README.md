# GLoSNeT

GLoSNeT predicts protein–ligand affinity by constructing structural protein patches and scoring their ligand interactions. The repository includes KIBA and DAVIS workflows and benchmark implementations for BALM, TSEDTA, PMHGT, GraphDTA, and DeepDTA.

The model is implemented in [`src/models/glosnet.py`](src/models/glosnet.py). Configs are in [`configs/glosnet`](configs/glosnet) and [`configs/benchmarks`](configs/benchmarks).

## Environment

Create the Conda environment, or install the CPU dependencies. PyTorch Geometric is included for GraphDTA and PMHGT.

```bash
conda env create -f environment.yaml
conda activate glosnet
```

For CPU-only installation, run `pip install -r requirements_cpu.txt`.

## Preprocessing

Run these from the repository root. ESMFold computes structural distance matrices; the protein embedding script creates the per-residue ESM cache used by GLoSNeT, BALM, and PMHGT.

```bash
python preprocessing/precompute_kiba_matrices.py
python preprocessing/precompute_davis_matrices.py
python scripts/precompute_protein_embeddings.py --config_filepath configs/glosnet/KIBA.yaml
python scripts/precompute_protein_embeddings.py --config_filepath configs/glosnet/DAVIS.yaml
```

GraphDTA also needs cached molecular graphs:

```bash
python scripts/precompute_drug_graphs.py --config_filepath configs/benchmarks/KIBA/GraphDTA.yaml
python scripts/precompute_drug_graphs.py --config_filepath configs/benchmarks/DAVIS/GraphDTA.yaml
```

PMHGT additionally expects a Uni-Mol feature cache at `precomputed_embeddings/unimol` with `index.json` and per-molecule feature files. 

## Train

Pass `--seeds 0` to run the seed-0 split saved in the config; the training script otherwise defaults to five seeds.

```bash
python scripts/train_benchmark.py --config_filepath configs/glosnet/KIBA.yaml --split_method random --seeds 0
python scripts/train_benchmark.py --config_filepath configs/glosnet/DAVIS.yaml --split_method random --seeds 0
```

For a baseline, substitute the config path, for example `configs/benchmarks/KIBA/GraphDTA.yaml`.
