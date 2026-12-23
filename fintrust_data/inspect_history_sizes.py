
import json
from pathlib import Path

from huggingface_hub import HfApi


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "tejhq"

REPO_ID = "tejhq/indian-markets"

YEARS = [2010, 2015, 2020, 2021, 2025, 2026]

def main():
    with (RAW_DIR / "revision_lock.json").open() as file:
        lock = json.load(file)

    revision = lock["revision"]

    paths = []

    for year in YEARS:
        paths.extend([
            f"nse/year={year}/nse_{year}.parquet",
            f"prices_adjusted/nse_{year}.parquet",
            f"actions/nse_{year}.parquet"
        ])

    api = HfApi()

    info = api.get_paths_info(
        repo_id=REPO_ID,
        paths=paths,
        repo_type="dataset",
        revision=revision
    )

    results = []

    print("\nHISTORICAL FILE SIZE INSPECTION")
    print("=" * 65)

    for item in info:
        size = getattr(item, "size", None)

        if size is None:
            size = 0

        record = {
            "path": item.path,
            "size_bytes": size,
            "size_mb": round(size / (1024 * 1024), 2)
        }

        results.append(record)

        print(f"\n{item.path}")
        print(f"Size: {record['size_mb']} MB")

    output = ROOT / "reports" / "day1" / "historical_file_sizes.json"
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w") as file:
        json.dump(results, file, indent=2)

    print("\nReport saved to:", output)


if __name__ == "__main__":
    main()
