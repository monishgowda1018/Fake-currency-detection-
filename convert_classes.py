from pathlib import Path

# Your 7 denominations
class_map = {
    "1d": 0,
    "5d": 1,
    "20": 2,
    "50": 3,
    "100": 4,
    "200": 5,
    "500": 6
}

# Folders to process
folders = [
    Path("train/labels"),
    Path("valid/labels"),
    Path("test/labels")
]

for folder in folders:
    if not folder.exists():
        print(f"Skipping: {folder}")
        continue

    for label_file in folder.glob("*.txt"):

        # Example:
        # 100_back_4.jpg.rf.xxxxx.txt
        filename = label_file.name.lower()

        detected_class = None

        for denomination in class_map:
            if filename.startswith(denomination + "_"):
                detected_class = class_map[denomination]
                break

        if detected_class is None:
            print(f"Could not identify: {label_file.name}")
            continue

        lines = label_file.read_text().splitlines()

        new_lines = []

        for line in lines:
            parts = line.split()

            if len(parts) >= 5:
                # Keep bounding box exactly the same
                parts[0] = str(detected_class)

            new_lines.append(" ".join(parts))

        label_file.write_text("\n".join(new_lines))

        print(f"Updated: {label_file.name} -> class {detected_class}")

print("\nDone!")