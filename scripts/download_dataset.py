"""
Script to download the PTB-XL dataset from PhysioNet.
Downloads to data/raw/ directory.
"""
import os
import subprocess
import sys


def main():
    # Project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(project_root, "data", "raw")
    os.makedirs(raw_dir, exist_ok=True)

    print("=" * 60)
    print("Downloading PTB-XL dataset from PhysioNet")
    print("=" * 60)
    print(f"Target directory: {raw_dir}")
    print("This may take a while (~2.8 GB)...\n")

    # Use wget to download
    cmd = [
        "wget", "-r", "-N", "-c", "-np",
        "-P", raw_dir,
        "https://physionet.org/files/ptb-xl/1.0.3/"
    ]

    try:
        subprocess.run(cmd, check=True)
        print("\nDownload complete!")
        print(f"Dataset location: {raw_dir}")
    except FileNotFoundError:
        print("wget not found. Trying alternative download with Python...")
        print("Please install wget or download manually from:")
        print("https://physionet.org/content/ptb-xl/1.0.3/")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"Download failed with error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
