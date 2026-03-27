"""
Parallel downloader for PTB-XL records500 dataset.
Uses multiple concurrent connections to speed up downloads.
"""
import os
import sys
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time

BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3/records500"
OUTPUT_DIR = Path("d:/CardiaNet/data/raw/PTB-XL/records500")

# PTB-XL has records 00001 to 21837, organized in folders by thousands
# Folder structure: records500/XXYYY/ where XX is the thousands group
FOLDERS = [f"{i:05d}" for i in range(0, 22000, 1000)]
# 00000, 01000, 02000, ..., 21000

def get_expected_files():
    """Generate list of all expected files (record_id from 1 to 21837)."""
    files = []
    for record_id in range(1, 21838):
        folder = f"{(record_id // 1000) * 1000:05d}"
        basename = f"{record_id:05d}_hr"
        files.append((folder, f"{basename}.dat"))
        files.append((folder, f"{basename}.hea"))
    return files

def get_missing_files(expected_files):
    """Check which files are missing locally."""
    missing = []
    for folder, filename in expected_files:
        local_path = OUTPUT_DIR / folder / filename
        if not local_path.exists():
            missing.append((folder, filename))
        elif filename.endswith('.dat') and local_path.stat().st_size != 120000:
            # .dat files should be exactly 120000 bytes (10 seconds * 500Hz * 12 leads * 2 bytes)
            missing.append((folder, filename))
    return missing

def download_file(folder, filename):
    """Download a single file."""
    url = f"{BASE_URL}/{folder}/{filename}"
    local_dir = OUTPUT_DIR / folder
    local_dir.mkdir(parents=True, exist_ok=True)
    local_path = local_dir / filename
    
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=30) as response:
            data = response.read()
            with open(local_path, 'wb') as f:
                f.write(data)
        return True, folder, filename, len(data)
    except Exception as e:
        return False, folder, filename, str(e)

def main():
    print("PTB-XL Records500 Parallel Downloader")
    print("=" * 50)
    
    # Get expected and missing files
    expected = get_expected_files()
    print(f"Total expected files: {len(expected)}")
    
    missing = get_missing_files(expected)
    print(f"Missing files: {len(missing)}")
    
    if not missing:
        print("All files already downloaded!")
        return
    
    # Count .dat and .hea separately
    missing_dat = sum(1 for _, f in missing if f.endswith('.dat'))
    missing_hea = sum(1 for _, f in missing if f.endswith('.hea'))
    print(f"Missing .dat: {missing_dat}, Missing .hea: {missing_hea}")
    print(f"Estimated download size: ~{missing_dat * 120000 / (1024*1024*1024):.2f} GB")
    print()
    
    # Download with parallel connections
    MAX_WORKERS = 20  # 20 parallel connections
    completed = 0
    failed = 0
    total_bytes = 0
    start_time = time.time()
    
    print(f"Starting download with {MAX_WORKERS} parallel connections...")
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(download_file, folder, filename): (folder, filename)
            for folder, filename in missing
        }
        
        for future in as_completed(futures):
            success, folder, filename, info = future.result()
            if success:
                completed += 1
                total_bytes += info
            else:
                failed += 1
            
            # Progress report every 100 files
            if (completed + failed) % 100 == 0:
                elapsed = time.time() - start_time
                speed = total_bytes / elapsed / 1024 if elapsed > 0 else 0
                pct = (completed + failed) / len(missing) * 100
                print(f"Progress: {completed + failed}/{len(missing)} ({pct:.1f}%) | "
                      f"Downloaded: {total_bytes/(1024*1024):.1f} MB | "
                      f"Speed: {speed:.1f} KB/s | "
                      f"Failed: {failed}")
    
    elapsed = time.time() - start_time
    print()
    print(f"Download complete!")
    print(f"Downloaded: {completed} files ({total_bytes/(1024*1024):.1f} MB)")
    print(f"Failed: {failed} files")
    print(f"Time: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"Average speed: {total_bytes/elapsed/1024:.1f} KB/s")
    
    # Retry failed files with fewer connections
    if failed > 0:
        print(f"\nRetrying {failed} failed files with 5 connections...")
        still_missing = get_missing_files(expected)
        retry_failed = 0
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = {
                executor.submit(download_file, folder, filename): (folder, filename)
                for folder, filename in still_missing
            }
            for future in as_completed(futures):
                success, folder, filename, info = future.result()
                if not success:
                    retry_failed += 1
        print(f"After retry: {retry_failed} files still failed")

if __name__ == "__main__":
    main()
