import os
import urllib.request
import time
from concurrent.futures import ThreadPoolExecutor

BASE_URL = "https://physionet.org/files/bidmc/1.0.0/bidmc_csv/"
DATA_DIR = os.path.join(os.getcwd(), "data", "bidmc_csv")
os.makedirs(DATA_DIR, exist_ok=True)

def download_file(filename):
    dest_path = os.path.join(DATA_DIR, filename)
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        return filename, "already exists"
    
    url = BASE_URL + filename
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=15) as resp, open(dest_path, 'wb') as f:
                f.write(resp.read())
            return filename, "downloaded"
        except Exception as e:
            if attempt == 2:
                return filename, f"failed: {e}"
            time.sleep(1)

def main():
    print(f"Target directory: {DATA_DIR}")
    # We need bidmc_01 to bidmc_53: Signals.csv, Numerics.csv, and optionally Breaths.csv
    files_to_download = []
    for i in range(1, 54):
        sid = f"{i:02d}"
        files_to_download.append(f"bidmc_{sid}_Signals.csv")
        files_to_download.append(f"bidmc_{sid}_Numerics.csv")
        files_to_download.append(f"bidmc_{sid}_Breaths.csv")
        files_to_download.append(f"bidmc_{sid}_Fix.txt")
    
    print(f"Total files scheduled: {len(files_to_download)}")
    start = time.time()
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(download_file, files_to_download))
    
    success_count = sum(1 for _, status in results if "failed" not in status)
    print(f"Completed {success_count}/{len(files_to_download)} files in {time.time() - start:.2f} seconds.")

if __name__ == "__main__":
    main()
