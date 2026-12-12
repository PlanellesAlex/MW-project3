import csv
import os


def initialize_csv(output_file_path: str, header: list[str], append: bool = False):
    """Create the output file with a header (or keep an existing one when resuming)."""
    if append and os.path.exists(output_file_path):
        return
    parent = os.path.dirname(output_file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_file_path, mode="w", newline="") as file:
        csv.writer(file).writerow(header)


def append_to_csv(file_path: str, data: list):
    with open(file_path, mode="a", newline="") as file:
        csv.writer(file).writerow(data)


def read_existing_keys(file_path: str, key_columns: list[str]) -> set[tuple]:
    if not os.path.exists(file_path):
        return set()
    keys = set()
    with open(file_path, newline="") as file:
        for row in csv.DictReader(file):
            keys.add(tuple(row[column] for column in key_columns))
    return keys
