#!/usr/bin/env python3
"""
Download additional VeReMi scenarios to increase dataset size.
Targets density=5 and density=7 at atk_density=0.3 for all attack types.
"""
import os, sys, time, urllib.request, tarfile

BASE_URL = "https://github.com/VeReMi-dataset/VeReMi/releases/download/v1.0/"
RAW_DIR = os.path.join("data", "veremi_final_dataset", "raw_tgz")
EXTRACT_DIR = os.path.join("data", "veremi_final_dataset", "extracted")

# Additional scenarios: density 5 + 7, atk_density 0.3, all attack types
EXTRA_FILES = [
    # Attack type 1, density 5, 0.3
    "veins_maat.uc1.14505230.180205_165605.tgz",
    "veins_maat.uc1.14505231.180205_165604.tgz",
    # Attack type 1, density 7, 0.3
    "veins_maat.uc1.14505247.180205_165727.tgz",
    # Attack type 2, density 5, 0.3
    "veins_maat.uc1.14505296.180205_170519.tgz",
    "veins_maat.uc1.14505297.180205_170506.tgz",
    # Attack type 2, density 7, 0.3
    "veins_maat.uc1.14505342.180205_171010.tgz",
    # Attack type 4, density 5, 0.3
    "veins_maat.uc1.14505451.180205_172215.tgz",
    "veins_maat.uc1.14505452.180205_172202.tgz",
    # Attack type 4, density 7, 0.3
    "veins_maat.uc1.14505511.180205_173553.tgz",
    # Attack type 8, density 5, 0.3
    "veins_maat.uc1.14505782.180205_182824.tgz",
    # Attack type 8, density 7, 0.3
    "veins_maat.uc1.14505930.180205_192941.tgz",
    # Attack type 16, density 5, 0.3
    "veins_maat.uc1.14505987.180205_195012.tgz",
    # Attack type 16, density 7, 0.3
    "veins_maat.uc1.14506016.180205_200240.tgz",
]

def download_file(url, dest):
    if os.path.exists(dest):
        print(f"  [SKIP] {os.path.basename(dest)}")
        return True
    print(f"  [DOWN] {os.path.basename(dest)}...", end="", flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            with open(dest, "wb") as f:
                while True:
                    chunk = resp.read(262144)
                    if not chunk: break
                    f.write(chunk)
        print(f" OK ({os.path.getsize(dest)/1024/1024:.1f} MB)")
        return True
    except Exception as e:
        print(f" FAILED: {e}")
        if os.path.exists(dest): os.remove(dest)
        return False

def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(EXTRACT_DIR, exist_ok=True)
    
    print(f"Downloading {len(EXTRA_FILES)} additional VeReMi scenarios...")
    ok = 0
    for fname in EXTRA_FILES:
        if download_file(BASE_URL + fname, os.path.join(RAW_DIR, fname)):
            ok += 1
        time.sleep(0.3)
    
    print(f"\nDownloaded {ok}/{len(EXTRA_FILES)}")
    
    print("\nExtracting...")
    for fname in EXTRA_FILES:
        tgz = os.path.join(RAW_DIR, fname)
        name = fname.replace(".tgz","")
        dest = os.path.join(EXTRACT_DIR, name)
        if os.path.exists(dest) and os.listdir(dest):
            print(f"  [SKIP] {name}")
            continue
        if not os.path.exists(tgz):
            continue
        try:
            with tarfile.open(tgz, "r:gz") as tar:
                tar.extractall(path=dest)
            print(f"  [EXT] {name}")
        except Exception as e:
            print(f"  [ERR] {name}: {e}")
    
    print("\nDone! Now re-run: python process_veremi_sybil.py")

if __name__ == "__main__":
    main()
