"""
Download and cache REAL public chemistry datasets for Wave 3 empirical verification.
All sources are public, benign, and cited with exact URLs and HTTP metadata.
Run via: C:\\Users\\blazi\\miniconda3\\envs\\emolecules\\python.exe experiments/download_datasets.py
"""
import gzip
import json
import os
import re
import time
import zlib
from pathlib import Path
import requests

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "eMolecules-ML-Research-Benchmark/1.0 (Academic/RDKit)"}


def fetch_emolecules_free_sample(max_lines=15000):
    """
    Check https://downloads.emolecules.com/free/ for the latest YYYY-MM-01/version.smi.gz
    and stream-decompress the first max_lines real eMolecules structures.
    """
    out_smi = DATA_DIR / "emolecules_sample.smi"
    meta = {"source": "eMolecules Free Public Dump", "base_url": "https://downloads.emolecules.com/free/"}
    try:
        r = requests.get("https://downloads.emolecules.com/free/", headers=HEADERS, timeout=20)
        r.raise_for_status()
        dates = sorted(set(re.findall(r'(\d{4}-\d{2}-\d{2})/', r.text)))
        meta["available_snapshots_count"] = len(dates)
        meta["latest_snapshot"] = dates[-1] if dates else None
        if not dates:
            raise RuntimeError("No YYYY-MM-DD directories found at downloads.emolecules.com/free/")

        # Try latest snapshot first, fallback to previous if version.smi.gz missing
        for snap in reversed(dates[-5:]):
            url = f"https://downloads.emolecules.com/free/{snap}/version.smi.gz"
            head = requests.head(url, headers=HEADERS, timeout=15)
            if head.status_code == 200:
                meta["download_url"] = url
                meta["content_length_bytes"] = int(head.headers.get("Content-Length", 0))
                meta["last_modified"] = head.headers.get("Last-Modified", "")
                print(f"[eMolecules] Streaming {max_lines} lines from {url} ({meta['content_length_bytes']/1e6:.1f} MB full file)...")
                t0 = time.time()
                resp = requests.get(url, headers=HEADERS, stream=True, timeout=30)
                resp.raise_for_status()
                decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                buf = ""
                lines = []
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    buf += decompressor.decompress(chunk).decode("utf-8", errors="ignore")
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        if line.strip():
                            lines.append(line.strip())
                            if len(lines) >= max_lines + 1:  # +1 for header
                                break
                    if len(lines) >= max_lines + 1:
                        break
                resp.close()
                with open(out_smi, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
                meta["sampled_records"] = len(lines) - 1
                meta["elapsed_sec"] = round(time.time() - t0, 2)
                meta["status"] = "ok"
                print(f"[eMolecules] Saved {meta['sampled_records']} real records in {meta['elapsed_sec']}s")
                return meta
    except Exception as e:
        meta["status"] = f"error: {e}"
        print(f"[eMolecules] Warning: {e}")
    return meta


def get_json_with_retry(url, retries=4, timeout=30):
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise last_err


def fetch_chembl_target_series():
    """
    Fetch real bioactive compounds (pChEMBL >= 6.0) across 8 distinct ChEMBL protein targets.
    """
    targets = {
        "EGFR": "CHEMBL203",
        "CDK2": "CHEMBL301",
        "DRD2": "CHEMBL217",
        "JAK2": "CHEMBL2971",
        "BACE1": "CHEMBL4822",
        "PARP1": "CHEMBL3105",
        "ESR1": "CHEMBL206",
        "MAPK14": "CHEMBL260",
    }
    out_json = DATA_DIR / "chembl_target_series.json"
    all_records = []
    per_target_counts = {}
    t0 = time.time()
    for tname, tid in targets.items():
        seen_mols = {}
        offset = 0
        limit = 150
        while len(seen_mols) < 200 and offset < 600:
            url = (
                f"https://www.ebi.ac.uk/chembl/api/data/activity.json"
                f"?target_chembl_id={tid}&pchembl_value__gte=6.0&limit={limit}&offset={offset}"
                f"&only=molecule_chembl_id,canonical_smiles,pchembl_value,document_year,document_chembl_id"
            )
            try:
                data = get_json_with_retry(url, retries=3, timeout=25)
            except Exception as e:
                print(f"[ChEMBL Targets] Warning on {tname} offset={offset}: {e}")
                break
            acts = data.get("activities", [])
            if not acts:
                break
            for a in acts:
                smi = a.get("canonical_smiles")
                mid = a.get("molecule_chembl_id")
                if smi and mid and mid not in seen_mols:
                    seen_mols[mid] = {
                        "molecule_chembl_id": mid,
                        "smiles": smi,
                        "target_name": tname,
                        "target_chembl_id": tid,
                        "pchembl_value": float(a["pchembl_value"]) if a.get("pchembl_value") else None,
                        "document_year": a.get("document_year"),
                        "document_chembl_id": a.get("document_chembl_id"),
                    }
            if len(acts) < limit:
                break
            offset += limit
        per_target_counts[tname] = len(seen_mols)
        all_records.extend(seen_mols.values())
        print(f"[ChEMBL Targets] {tname} ({tid}): {len(seen_mols)} unique active ligands", flush=True)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_records, f)
    return {
        "source": "ChEMBL REST API (ebi.ac.uk/chembl/api/data/activity.json)",
        "total_unique_ligands": len(all_records),
        "per_target_counts": per_target_counts,
        "elapsed_sec": round(time.time() - t0, 2),
        "status": "ok",
    }


def fetch_chembl_approved_drugs():
    """
    Fetch >= 100 real FDA-approved small-molecule drugs (max_phase=4) from ChEMBL
    for the benign watchlist proxy in Experiment 05.
    """
    out_json = DATA_DIR / "chembl_approved_drugs.json"
    t0 = time.time()
    records = []
    base_url = "https://www.ebi.ac.uk/chembl/api/data/molecule.json?max_phase=4&molecule_type=Small%20molecule&limit=100&only=molecule_chembl_id,pref_name,molecule_structures,molecule_properties,first_approval"
    for offset in [0, 100, 200]:
        url = f"{base_url}&offset={offset}"
        data = get_json_with_retry(url, retries=3, timeout=25)
        for m in data.get("molecules", []):
            structs = m.get("molecule_structures") or {}
            smi = structs.get("canonical_smiles")
            props = m.get("molecule_properties") or {}
            mw = props.get("full_mwt")
            if smi and mw:
                try:
                    mw_f = float(mw)
                except ValueError:
                    continue
                if 150.0 <= mw_f <= 650.0 and "." not in smi:
                    records.append({
                        "molecule_chembl_id": m.get("molecule_chembl_id"),
                        "pref_name": m.get("pref_name") or m.get("molecule_chembl_id"),
                        "smiles": smi,
                        "mw": mw_f,
                        "first_approval": m.get("first_approval"),
                    })
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"[ChEMBL Approved Drugs] Saved {len(records)} clean approved small-molecule drugs in {time.time()-t0:.1f}s", flush=True)
    return {
        "source": base_url,
        "count": len(records),
        "elapsed_sec": round(time.time() - t0, 2),
        "status": "ok",
    }


def fetch_perera_suzuki_hte():
    """
    Download real Perera et al. (Science 2018) Suzuki-Miyaura HTE yield dataset (5,760 reactions)
    from public GitHub repositories (rxn_yields / edboplus).
    """
    candidates = [
        ("rxn_yields_suzuki_tsv", "https://raw.githubusercontent.com/rxn4chemistry/rxn_yields/master/data/Suzuki-Miyaura/random_split_0.tsv"),
        ("rxn_yields_suzuki_xlsx", "https://raw.githubusercontent.com/rxn4chemistry/rxn_yields/master/data/Suzuki-Miyaura/aap9112_Data_File_S1.xlsx"),
        ("edbo_suzuki_csv", "https://raw.githubusercontent.com/b-shields/edbo/master/examples/data/suzuki_hte.csv"),
        ("edboplus_suzuki_csv", "https://raw.githubusercontent.com/doyle-lab-ucla/edboplus/main/examples/data/suzuki_hte.csv"),
        ("rxn_yields_bh_tsv", "https://raw.githubusercontent.com/rxn4chemistry/rxn_yields/master/data/Buchwald-Hartwig/FullCV_01/train.tsv"),
    ]
    for name, url in candidates:
        try:
            r = requests.get(url, headers=HEADERS, timeout=25)
            if r.status_code == 200 and len(r.content) > 5000:
                ext = url.split(".")[-1]
                out_path = DATA_DIR / f"perera_suzuki_hte.{ext}"
                with open(out_path, "wb") as f:
                    f.write(r.content)
                print(f"[Perera HTE] Downloaded {name} ({len(r.content)/1024:.1f} KB) from {url}")
                return {
                    "source": name,
                    "url": url,
                    "bytes": len(r.content),
                    "local_path": str(out_path),
                    "status": "ok",
                }
        except Exception as e:
            print(f"[Perera HTE] Candidate {name} failed: {e}")
    return {"status": "unavailable"}


def main():
    manifest = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    manifest["emolecules_free"] = fetch_emolecules_free_sample(max_lines=15000)
    manifest["chembl_target_series"] = fetch_chembl_target_series()
    manifest["chembl_approved_drugs"] = fetch_chembl_approved_drugs()
    manifest["perera_suzuki_hte"] = fetch_perera_suzuki_hte()
    manifest_path = DATA_DIR / "dataset_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("\n=== DOWNLOAD MANIFEST ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
