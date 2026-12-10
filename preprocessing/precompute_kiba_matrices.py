#!/usr/bin/env python3
"""
Precompute distance matrices for unique protein sequences from process.csv
(not the HF dataset), because the trainer uses this CSV.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import distance_matrix
from tqdm import tqdm
from transformers import AutoTokenizer, EsmForProteinFolding
import gc


def protein_sequence_hash(sequence):
    # Must match StructuralDistanceMatrixStore._path_for_sequence exactly
    return hashlib.sha256(sequence.strip().encode("utf-8")).hexdigest()[:16]


def get_ca_distance_matrix(sequence, model, tokenizer, device):
    inputs = tokenizer([sequence], return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    positions = outputs["positions"].cpu().numpy()
    ca_positions = positions[-1, 0, :, 1, :]      # (L, 3)
    dist_matrix = distance_matrix(ca_positions, ca_positions)
    return dist_matrix.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Precompute protein distance matrices from process.csv")
    parser.add_argument("--csv-path", type=str, default="src/datasets/KIBA/process.csv",
                        help="Path to the CSV file used for training (must contain a 'Target' column)")
    parser.add_argument("--output-dir", type=str, default="matrices",
                        help="Root output directory for precomputed matrices.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run ESMFold on")
    parser.add_argument("--force", action="store_true",
                        help="Recompute matrices even if they already exist")
    parser.add_argument("--max-length", type=int, default=1024,
                        help="Maximum protein sequence length to process (default: 1024)")
    args = parser.parse_args()

    # 1. Load protein sequences from process.csv
    print(f"Loading protein sequences from '{args.csv_path}'...")
    df = pd.read_csv(args.csv_path)
    if "Target" not in df.columns:
        raise ValueError(f"CSV must contain a 'Target' column. Found: {df.columns.tolist()}")

    # Extract unique strings, keep exactly as they appear (do NOT strip internal whitespace)
    protein_sequences = df["Target"].dropna().astype(str).tolist()
    unique_proteins = list(set(protein_sequences))
    total_unique = len(unique_proteins)
    print(f"Total unique protein sequences found in CSV: {total_unique}")

    # Filter by maximum length
    max_len = args.max_length
    filtered_proteins = [seq for seq in unique_proteins if len(seq) < max_len]
    print(f"Keeping {len(filtered_proteins)} sequences with length < {max_len} (discarded {total_unique - len(filtered_proteins)}).")

    # Optional: sort by length for stable ordering
    filtered_proteins = sorted(filtered_proteins, key=len)

    # 2. Create output directory (still named after the original HF dataset, because the trainer looks there)
    dataset_name = "amirhallaji_kiba"  # keep this fixed
    out_dir = Path(args.output_dir) / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 3. Load ESMFold model and tokenizer (once)
    print("Loading ESMFold model...")
    model_name = "facebook/esmfold_v1"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.clean_up_tokenization_spaces = True
    model = EsmForProteinFolding.from_pretrained(model_name)
    model = model.to(args.device)
    model.eval()
    print("Model loaded.")

    # 4. Precompute matrices for each filtered protein
    protein_info = {}

    for idx, seq in enumerate(tqdm(filtered_proteins, desc="Computing matrices")):
        prot_id = protein_sequence_hash(seq)
        npz_path = out_dir / f"{prot_id}.npz"
        json_path = out_dir / f"{prot_id}.json"

        # Skip if already exists (unless force)
        if npz_path.exists() and json_path.exists() and not args.force:
            protein_info[prot_id] = {
                "sequence": seq,
                "sequence_hash": prot_id,
                "npz_file": npz_path.name,
                "json_file": json_path.name,
                "length": len(seq),
            }
            continue

        try:
            matrix = get_ca_distance_matrix(seq, model, tokenizer, args.device)

            np.savez_compressed(npz_path, matrix=matrix)
            with open(json_path, "w") as f:
                json.dump(matrix.tolist(), f)
            protein_info[prot_id] = {
                "sequence": seq,
                "sequence_hash": prot_id,
                "npz_file": npz_path.name,
                "json_file": json_path.name,
                "length": len(seq)
            }
        except Exception as e:
            print(f"Failed for {prot_id}: {e}")
            continue
        finally:
            if 'matrix' in locals():
                del matrix
            if torch.cuda.is_available() and str(args.device).startswith("cuda"):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            gc.collect()

    # 5. Save the index file
    index_file = out_dir / "protein_index.json"
    with open(index_file, "w") as f:
        json.dump(protein_info, f, indent=2)
    print(f"Protein index saved to {index_file}")

    # 6. Generate interactive HTML viewer
    generate_html_viewer(protein_info, out_dir, dataset_name)
    print("\nAll done! Open the generated 'viewer.html' file in a browser.")


def generate_html_viewer(protein_info, out_dir, dataset_name):
    # ... (keep this function exactly as you already have it, unchanged)
    options = []
    for pid, info in protein_info.items():
        seq = info["sequence"]
        short_seq = seq[:40] + "…" if len(seq) > 40 else seq
        label = f"{pid} | len={len(seq)} | {short_seq}"
        options.append([label, pid])

    js_data = {}
    for pid, info in protein_info.items():
        json_rel_path = Path(info["json_file"]).name
        js_data[pid] = {
            "json_file": json_rel_path,
            "length": info["length"]
        }

    html_template = f"""<!DOCTYPE html>
<html>
<head>
    <title>Protein Distance Matrix Viewer - {dataset_name}</title>
    <script src="https://cdn.plot.ly/plotly-2.27.1.min.js" charset="utf-8"></script>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        .container {{ max-width: 1000px; margin: auto; }}
        select, button {{ padding: 8px 12px; font-size: 14px; margin-right: 10px; }}
        #plot {{ margin-top: 20px; }}
        .info {{ margin-top: 10px; font-size: 12px; color: #555; }}
    </style>
</head>
<body>
<div class="container">
    <h2>Protein Cα Distance Matrix Viewer – {dataset_name}</h2>
    <div>
        <label for="proteinSelect">Select protein:</label>
        <select id="proteinSelect"></select>
        <button id="loadBtn">Load matrix</button>
    </div>
    <div id="plot"></div>
    <div class="info" id="info"></div>
</div>

<script>
    const proteinData = LOAD_DATA_PLACEHOLDER;
    const selectEl = document.getElementById('proteinSelect');
    const loadBtn = document.getElementById('loadBtn');
    const plotDiv = document.getElementById('plot');
    const infoDiv = document.getElementById('info');

    const options = LOAD_OPTIONS_PLACEHOLDER;
    for (const [label, pid] of options) {{
        const option = document.createElement('option');
        option.value = pid;
        option.textContent = label;
        selectEl.appendChild(option);
    }}

    async function loadAndPlot(pid) {{
        const jsonFile = proteinData[pid].json_file;
        infoDiv.innerHTML = `Loading matrix from ${{jsonFile}} ...`;
        try {{
            const response = await fetch(jsonFile);
            if (!response.ok) throw new Error(`HTTP ${{response.status}}`);
            const matrix = await response.json();

            const trace = {{
                z: matrix,
                type: 'heatmap',
                colorscale: 'Viridis',
                zmid: matrix.flat[Math.floor(matrix.flat.length/2)]
            }};
            const layout = {{
                title: `Distance matrix – ${{pid}} (length ${{proteinData[pid].length}})`,
                xaxis: {{ title: 'Residue index' }},
                yaxis: {{ title: 'Residue index' }},
                coloraxis: {{ colorbar: {{ title: 'Distance (Å)' }} }}
            }};
            Plotly.newPlot(plotDiv, [trace], layout);
            infoDiv.innerHTML = `Matrix shape: ${{matrix.length}} x ${{matrix[0].length}}`;
        }} catch (err) {{
            infoDiv.innerHTML = `Error loading matrix: ${{err.message}}`;
            console.error(err);
        }}
    }}

    loadBtn.addEventListener('click', () => {{
        const pid = selectEl.value;
        if (pid) loadAndPlot(pid);
    }});

    if (options.length > 0) loadAndPlot(options[0][1]);
</script>
</body>
</html>
"""
    import json as json_module
    html_content = html_template.replace("LOAD_DATA_PLACEHOLDER", json_module.dumps(js_data))
    html_content = html_content.replace("LOAD_OPTIONS_PLACEHOLDER", json_module.dumps(options))

    out_html = out_dir / "viewer.html"
    with open(out_html, "w") as f:
        f.write(html_content)
    print(f"Interactive viewer generated: {out_html}")


if __name__ == "__main__":
    main()