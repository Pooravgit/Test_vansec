#!/usr/bin/env python3
"""
Download a large set of VeReMi scenarios for robust Sybil detection training.
Focus on density 5 + 7 (more vehicles per scenario = more data per file).
Cover ALL attack types and multiple attacker densities.
"""
import os, time, urllib.request, tarfile, glob

BASE_URL = "https://github.com/VeReMi-dataset/VeReMi/releases/download/v1.0/"
RAW_DIR = os.path.join("data", "veremi_final_dataset", "raw_tgz")
EXTRACT_DIR = os.path.join("data", "veremi_final_dataset", "extracted")

# Full download list: density 5+7, attacker density 0.1-0.3, all attack types
# Each file is 1-50MB, targeting ~30 additional scenarios
FILES = [
    # ---- Attack Type 1 (Constant Position) ----
    # density 5, atk_density 0.1
    "veins_maat.uc1.14505217.180205_165512.tgz",
    "veins_maat.uc1.14505220.180205_165459.tgz",
    # density 5, atk_density 0.2
    "veins_maat.uc1.14505224.180205_165538.tgz",
    "veins_maat.uc1.14505226.180205_165525.tgz",
    # density 7, atk_density 0.2
    "veins_maat.uc1.14505241.180205_165658.tgz",
    "veins_maat.uc1.14505242.180205_165658.tgz",
    # density 7, atk_density 0.3
    "veins_maat.uc1.14505249.180205_165725.tgz",
    "veins_maat.uc1.14505250.180205_165725.tgz",
    
    # ---- Attack Type 2 (Constant Position Offset) ----
    # density 5, atk_density 0.1
    "veins_maat.uc1.14505274.180205_170128.tgz",
    # density 5, atk_density 0.2
    "veins_maat.uc1.14505286.180205_170242.tgz",
    # density 7, atk_density 0.1
    "veins_maat.uc1.14505302.180205_170701.tgz",
    # density 7, atk_density 0.2
    "veins_maat.uc1.14505320.180205_170849.tgz",
    
    # ---- Attack Type 4 (Random Position) ----
    # density 5, atk_density 0.1
    "veins_maat.uc1.14505434.180205_172002.tgz",
    # density 5, atk_density 0.2
    "veins_maat.uc1.14505440.180205_172032.tgz",
    # density 7, atk_density 0.1
    "veins_maat.uc1.14505463.180205_172454.tgz",
    # density 7, atk_density 0.2
    "veins_maat.uc1.14505498.180205_173315.tgz",
    
    # ---- Attack Type 8 (Random Position Offset) ----
    # density 5, atk_density 0.1
    "veins_maat.uc1.14505582.180205_175442.tgz",
    # density 5, atk_density 0.2
    "veins_maat.uc1.14505681.180205_181326.tgz",
    # density 7, atk_density 0.1
    "veins_maat.uc1.14505829.180205_184345.tgz",
    # density 7, atk_density 0.2
    "veins_maat.uc1.14505918.180205_192512.tgz",
    
    # ---- Attack Type 16 (Eventual Stop) ----
    # density 3, atk_density 0.1
    "veins_maat.uc1.14505946.180205_193418.tgz",
    "veins_maat.uc1.14505955.180205_193736.tgz",
    # density 3, atk_density 0.2
    "veins_maat.uc1.14505960.180205_194129.tgz",
    "veins_maat.uc1.14505961.180205_194115.tgz",
    # density 5, atk_density 0.1
    "veins_maat.uc1.14505977.180205_194729.tgz",
    "veins_maat.uc1.14505978.180205_194848.tgz",
    # density 5, atk_density 0.2
    "veins_maat.uc1.14505982.180205_194910.tgz",
    # density 5, atk_density 0.3
    "veins_maat.uc1.14505988.180205_195028.tgz",
    # density 7, atk_density 0.1
    "veins_maat.uc1.14505998.180205_195601.tgz",
    # density 7, atk_density 0.2
    "veins_maat.uc1.14506010.180205_200124.tgz",
    # density 7, atk_density 0.3
    "veins_maat.uc1.14506018.180205_200359.tgz",
]

def download_file(url, dest):
    if os.path.exists(dest):
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = resp.read()
        with open(dest, "wb") as f:
            f.write(data)
        print(f"  OK {os.path.basename(dest)} ({len(data)/1024/1024:.1f}MB)")
        return True
    except Exception as e:
        print(f"  FAIL {os.path.basename(dest)}: {e}")
        if os.path.exists(dest):
            os.remove(dest)
        return False

def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(EXTRACT_DIR, exist_ok=True)
    
    # Skip already downloaded
    existing = set(os.listdir(RAW_DIR))
    to_download = [f for f in FILES if f not in existing]
    
    print(f"=== VeReMi Bulk Download ===")
    print(f"Total targets: {len(FILES)}")
    print(f"Already have:  {len(FILES) - len(to_download)}")
    print(f"To download:   {len(to_download)}")
    print()
    
    ok = len(FILES) - len(to_download)
    for i, fname in enumerate(to_download):
        print(f"[{i+1}/{len(to_download)}]", end="")
        if download_file(BASE_URL + fname, os.path.join(RAW_DIR, fname)):
            ok += 1
        time.sleep(0.3)
    
    print(f"\n=== Downloaded: {ok}/{len(FILES)} ===")
    
    # Extract all
    print(f"\n=== Extracting ===")
    for fname in FILES:
        tgz = os.path.join(RAW_DIR, fname)
        name = fname.replace(".tgz", "")
        dest = os.path.join(EXTRACT_DIR, name)
        if not os.path.exists(tgz):
            continue
        if os.path.exists(dest) and os.listdir(dest):
            continue
        try:
            with tarfile.open(tgz, "r:gz") as tar:
                tar.extractall(path=dest)
            print(f"  Extracted {name}")
        except Exception as e:
            print(f"  Error {name}: {e}")
    
    # Count total extracted
    total = len([d for d in os.listdir(EXTRACT_DIR) if os.path.isdir(os.path.join(EXTRACT_DIR, d))])
    print(f"\n=== Total extracted scenarios: {total} ===")

if __name__ == "__main__":
    main()
