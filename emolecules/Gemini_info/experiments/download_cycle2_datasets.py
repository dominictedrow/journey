"""
Download Cycle 2 REAL public chemistry datasets into experiments/data/:
1. Real aqueous/organic solubility & DMSO precipitation datasets (AqSolDB / ESOL / Zenodo 4767511 / BigSolDB 15094979)
2. Real PROTAC structures (PROTAC-8K Zenodo 14728925 or ChEMBL bRo5 clinical/bioactive MW >= 650)
3. Real clinical/patented reference compounds from ChEMBL (max_phase >= 1) for FTO patent-distance oracle
"""
import json
import time
from pathlib import Path
import requests

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "eMolecules-ML-Cycle2-Benchmark/1.0 (Academic/RDKit)"}


def fetch_zenodo_small_file(record_id, prefix, max_bytes=25_000_000):
    """Query Zenodo REST API and download the first CSV/TSV/SDF/XLSX file <= max_bytes."""
    api_url = f"https://zenodo.org/api/records/{record_id}"
    try:
        r = requests.get(api_url, headers=HEADERS, timeout=20)
        if r.status_code != 200:
            return {"status": f"http_{r.status_code}", "api_url": api_url}
        rec = r.json()
        files = rec.get("files", [])
        # Prefer CSV/TSV/XLSX files
        cand = sorted(
            [f for f in files if f.get("size", 0) <= max_bytes and any(f.get("key", "").lower().endswith(ext) for ext in (".csv", ".tsv", ".xlsx", ".smi", ".txt"))],
            key=lambda x: x.get("size", 0),
        )
        if not cand:
            return {"status": "no_suitable_file", "files": [f.get("key") for f in files[:10]]}
        target = cand[0]
        dl_url = target["links"]["self"]
        fname = f"{prefix}_{target['key'].replace('/', '_')}"
        out_path = DATA_DIR / fname
        t0 = time.time()
        resp = requests.get(dl_url, headers=HEADERS, timeout=60)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        print(f"[Zenodo {record_id}] Downloaded {fname} ({len(resp.content)/1024:.1f} KB) in {time.time()-t0:.1f}s", flush=True)
        return {
            "status": "ok",
            "doi": f"10.5281/zenodo.{record_id}",
            "download_url": dl_url,
            "local_path": str(out_path),
            "bytes": len(resp.content),
        }
    except Exception as e:
        print(f"[Zenodo {record_id}] Failed: {e}", flush=True)
        return {"status": f"error: {e}"}


def fetch_aqsoldb():
    candidates = [
        ("AqSolDB_HarvardDataverse", "https://dataverse.harvard.edu/api/access/datafile/3407241"),
        ("AqSolDB_GitHub_maomlab", "https://raw.githubusercontent.com/maomlab/AqSolDB/master/data/curated-solubility-dataset.csv"),
        ("AqSolDB_GitHub_Sorkun", "https://raw.githubusercontent.com/Sorkun/AqSolDB/master/data/curated-solubility-dataset.csv"),
        ("Delaney_ESOL_DeepChem", "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv"),
    ]
    for name, url in candidates:
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            if r.status_code == 200 and len(r.content) > 50_000 and b"SMILES" in r.content[:2000].upper():
                out_path = DATA_DIR / "aqsoldb_real.csv"
                out_path.write_bytes(r.content)
                print(f"[AqSolDB] Downloaded {name} ({len(r.content)/1024:.1f} KB) from {url}", flush=True)
                return {"status": "ok", "source": name, "url": url, "bytes": len(r.content), "local_path": str(out_path)}
        except Exception as e:
            print(f"[AqSolDB] {name} failed: {e}", flush=True)
    return {"status": "unavailable"}


def fetch_chembl_clinical_and_bro5():
    """Fetch real ChEMBL clinical molecules (max_phase >= 2) for FTO patent-distance oracle."""
    out_path = DATA_DIR / "chembl_clinical_patented.json"
    t0 = time.time()
    records = []
    base = "https://www.ebi.ac.uk/chembl/api/data/molecule.json?max_phase__gte=2&molecule_type=Small%20molecule&limit=150&only=molecule_chembl_id,pref_name,max_phase,molecule_structures,molecule_properties"
    for offset in [0, 150, 300, 450, 600]:
        try:
            r = requests.get(f"{base}&offset={offset}", headers=HEADERS, timeout=25)
            r.raise_for_status()
            for m in r.json().get("molecules", []):
                smi = (m.get("molecule_structures") or {}).get("canonical_smiles")
                mw = (m.get("molecule_properties") or {}).get("full_mwt")
                if smi and mw and "." not in smi:
                    records.append({
                        "chembl_id": m.get("molecule_chembl_id"),
                        "pref_name": m.get("pref_name"),
                        "max_phase": m.get("max_phase"),
                        "smiles": smi,
                        "mw": float(mw),
                    })
        except Exception as e:
            print(f"[ChEMBL Clinical] offset={offset} warning: {e}", flush=True)
            break
    out_path.write_text(json.dumps(records), encoding="utf-8")
    print(f"[ChEMBL Clinical] Saved {len(records)} clinical/approved drugs in {time.time()-t0:.1f}s", flush=True)
    return {"status": "ok", "count": len(records), "local_path": str(out_path)}


def main():
    manifest = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    manifest["aqsoldb"] = fetch_aqsoldb()
    manifest["dmso_precip_zenodo_4767511"] = fetch_zenodo_small_file("4767511", "dmso_precip")
    manifest["bigsoldb_zenodo_15094979"] = fetch_zenodo_small_file("15094979", "bigsoldb", max_bytes=30_000_000)
    manifest["protac8k_zenodo_14728925"] = fetch_zenodo_small_file("14728925", "protac8k", max_bytes=30_000_000)
    manifest["chembl_clinical_patented"] = fetch_chembl_clinical_and_bro5()
    (DATA_DIR / "cycle2_dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== CYCLE 2 MANIFEST ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
