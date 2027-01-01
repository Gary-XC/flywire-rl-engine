"""Inspect live Janelia neuPrint MCNS datasets, ROIs, neuron schema, and mesh fetch."""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from neuprint import Client, fetch_all_rois, fetch_primary_rois, fetch_roi_hierarchy


def main() -> None:
    load_dotenv()
    token = os.environ.get("NEUPRINT_APPLICATION_CREDENTIALS", "").strip()
    if not token:
        raise RuntimeError("NEUPRINT_APPLICATION_CREDENTIALS is missing from environment/.env")

    server = os.environ.get("NEUPRINT_SERVER", "https://neuprint.janelia.org")
    dataset = os.environ.get("NEUPRINT_DATASET", "male-cns:v1.0.1")
    client = Client(server, dataset=dataset, token=token, progress=False)
    datasets = client.fetch_datasets()
    print("=== DATASETS ===")
    for name, meta in datasets.items():
        print(f"  {name}: last-mod={meta.get('last-mod')}, uuid={str(meta.get('uuid', ''))[:10]}")

    print(f"\n=== SELECTED DATASET: {dataset} ===")

    primary_rois = fetch_primary_rois(client=client)
    all_rois = fetch_all_rois(client=client)
    print(f"Primary ROIs ({len(primary_rois)}): {primary_rois[:40]}")
    if len(primary_rois) > 40:
        print(f"  ... ({len(primary_rois) - 40} more)")
    print(f"All ROIs count: {len(all_rois)}")

    roi_hierarchy = fetch_roi_hierarchy(include_subprimary=False, client=client)
    print("\n=== ROI HIERARCHY (top levels) ===")
    if isinstance(roi_hierarchy, dict):
        for k, v in roi_hierarchy.items():
            subkeys = list(v.keys())[:12] if isinstance(v, dict) else []
            print(f"  {k}: {subkeys}")

    # Inspect neuron property keys and categorical distributions
    sample_df = client.fetch_custom(
        "MATCH (n:Neuron) WHERE n.pre > 0 AND n.post > 0 RETURN keys(n) AS prop_keys LIMIT 20"
    )
    all_keys: set[str] = set()
    for ks in sample_df["prop_keys"]:
        all_keys.update(ks)
    print(f"\n=== NEURON PROPERTY KEYS ({len(all_keys)}) ===")
    print(" ", sorted(all_keys))

    for col in ("superclass", "class", "predictedNt", "consensusNt", "nt", "status"):
        if col in all_keys:
            df_counts = client.fetch_custom(
                f"MATCH (n:Neuron) WHERE n.{col} IS NOT NULL "
                f"RETURN n.{col} AS val, count(n) AS cnt ORDER BY cnt DESC LIMIT 25"
            )
            print(f"\n=== TOP {col} VALUES ===")
            for _, row in df_counts.iterrows():
                print(f"  {row['val']}: {row['cnt']}")

    # Inspect ROIs matching Optic Lobe, Central Complex, Mushroom Body, VNC
    interesting = [
        r
        for r in all_rois
        if any(
            pat in r
            for pat in (
                "OL",
                "ME(",
                "LO(",
                "LOP(",
                "MB(",
                "CA(",
                "PED",
                "EB",
                "FB",
                "PB",
                "CX",
                "VNC",
                "LegNp",
                "T1",
                "T2",
                "T3",
                "WTct",
                "ANm",
                "GNG",
                "CV",
            )
        )
    ]
    print(f"\n=== MATCHING KEY ROIS ({len(interesting)}) ===")
    print(" ", sorted(interesting)[:60])

    # Check if navis can fetch an ROI mesh from this dataset
    import navis.interfaces.neuprint as neu

    probe_roi = "EB" if "EB" in all_rois else primary_rois[0]
    mesh = neu.fetch_roi(probe_roi, client=client)
    print(
        f"\n=== NAVIS FETCH_ROI TEST ({probe_roi}) ===\n"
        f"  type={type(mesh)}, vertices={len(mesh.vertices)}, faces={len(mesh.faces)}"
    )

    out_path = Path("data/cache/mcns_schema_inspection.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "server": server,
                "dataset": dataset,
                "available_datasets": list(datasets.keys()),
                "primary_rois": primary_rois,
                "all_rois": all_rois,
                "neuron_property_keys": sorted(all_keys),
                "interesting_rois": sorted(interesting),
                "probe_roi": {
                    "name": probe_roi,
                    "vertices": int(len(mesh.vertices)),
                    "faces": int(len(mesh.faces)),
                },
            },
            indent=2,
        )
    )
    print(f"\nSaved inspection summary to {out_path}")


if __name__ == "__main__":
    main()
