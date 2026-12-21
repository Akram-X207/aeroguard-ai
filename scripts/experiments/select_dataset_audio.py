
import csv
import shutil
from pathlib import Path
from collections import defaultdict

PROJECT = Path(__file__).resolve().parent

ESC_ROOT = PROJECT / "datasets" / "raw" / "ESC-50" / "ESC-50-master"
AERO_ROOT = PROJECT / "datasets" / "raw" / "AeroSonicDB"
TEST_ROOT = PROJECT / "test_audio"

# ESC-50 categories selected for our evaluation
ESC_SELECTION = {
    "normal": [
        "breathing",
        "coughing",
        "laughing",
        "sneezing",
        "snoring",
    ],
    "aircraft": [
        "airplane",
        "engine",
        "helicopter",
    ],
}

def copy_recording(source, destination, new_name):
    destination.mkdir(parents=True, exist_ok=True)

    target = destination / new_name

    if target.exists():
        return False

    shutil.copy2(source, target)
    return True


def select_esc50():
    print("\nSelecting ESC-50 recordings...")

    metadata_file = ESC_ROOT / "meta" / "esc50.csv"
    audio_folder = ESC_ROOT / "audio"

    copied = defaultdict(int)

    with open(metadata_file, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            category = row["category"]

            destination_category = None

            for folder, categories in ESC_SELECTION.items():
                if category in categories:
                    destination_category = folder
                    break

            if destination_category is None:
                continue

            filename = row["filename"]
            source = audio_folder / filename

            if not source.exists():
                print("Missing ESC-50 file:", filename)
                continue

            target_folder = TEST_ROOT / destination_category

            if copy_recording(
                source,
                target_folder,
                "ESC50_" + filename
            ):
                copied[destination_category] += 1

    print("ESC-50 selection complete.")

    for folder, count in copied.items():
        print(folder, ":", count, "new recordings")


def select_aerosonic():
    print("\nSelecting AeroSonicDB recordings...")

    metadata_file = AERO_ROOT / "sample_meta.csv"
    audio_folder = AERO_ROOT / "audio"

    # Build filename-to-path lookup for WAV files
    wav_lookup = {
        path.name: path
        for path in audio_folder.rglob("*.wav")
    }

    with open(metadata_file, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    # Group recordings by engine type
    groups = defaultdict(list)

    for row in rows:
        filename = row["filename"]
        hex_id = row["hex_id"]
        engine_type = row["engtype"]

        if filename not in wav_lookup:
            continue

        groups[engine_type].append(row)

    copied = 0
    selected_aircraft = set()

    # Select up to 10 recordings per engine type,
    # preferring different aircraft identifiers.
    for engine_type in sorted(groups):
        count_for_type = 0

        candidates = sorted(
            groups[engine_type],
            key=lambda row: (row["hex_id"], row["filename"])
        )

        for row in candidates:
            hex_id = row["hex_id"]

            if hex_id in selected_aircraft:
                continue

            source = wav_lookup[row["filename"]]

            new_name = (
                "AERO_"
                + engine_type.replace(" ", "_")
                + "_"
                + row["filename"]
            )

            if copy_recording(
                source,
                TEST_ROOT / "aircraft",
                new_name
            ):
                copied += 1

            selected_aircraft.add(hex_id)
            count_for_type += 1

            if count_for_type >= 10:
                break

    print("AeroSonicDB selection complete.")
    print("New aircraft recordings copied:", copied)


def main():
    print("Cockpit Guard Dataset Selection")
    print("--------------------------------")

    select_esc50()
    select_aerosonic()

    print("\nFinal folder counts:")

    for folder in ["aircraft", "normal", "distress", "mixed"]:
        path = TEST_ROOT / folder

        count = sum(1 for item in path.glob("*") if item.is_file())

        print(folder, ":", count, "files")

    print("\nOriginal datasets were not modified.")


if __name__ == "__main__":
    main()
