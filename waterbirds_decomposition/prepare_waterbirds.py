from pathlib import Path
from datasets import load_dataset
from PIL import Image
import pandas as pd

# Load Waterbirds from Hugging Face
ds = load_dataset("grodino/waterbirds")

# Create output directory
root = Path("datasets/waterbirds_official")
(root / "images").mkdir(parents=True, exist_ok=True)

rows = []

# Convert the dataset into AFR's expected format
for split_name, split_id in [
    ("train", 0),
    ("validation", 1),
    ("test", 2),
]:
    print(f"Converting {split_name}...", flush=True)

    for i, item in enumerate(ds[split_name]):
        filename = f"images/{split_name}_{i:05d}.jpg"

        # Save image
        item["image"].convert("RGB").save(
            root / filename,
            format="JPEG",
            quality=95
        )

        # Save metadata
        rows.append({
            "img_id": len(rows),
            "img_filename": filename,
            "y": int(item["label"]),
            "place": int(item["place"]),
            "split": split_id,
        })

# Write metadata.csv
df = pd.DataFrame(rows)
df.to_csv(root / "metadata.csv", index=False)

print(f"Finished: {len(df)} images")
print("Metadata:", root / "metadata.csv")
