import csv
import json
from pathlib import Path


class TrainingLogger:
    def __init__(
        self,
        output_dir,
        *,
        timestamp,
        metadata,
        fieldnames,
    ):
        output_dir = Path(output_dir)
        self.path = output_dir / f"training_log_{timestamp}.csv"
        self.metadata_path = output_dir / "training_metadata.json"
        self.fieldnames = list(fieldnames)

        with self.metadata_path.open("w", encoding="utf-8") as metadata_file:
            json.dump(metadata, metadata_file, sort_keys=True, indent=2)
            metadata_file.write("\n")

        with self.path.open("w", newline="", encoding="utf-8") as log_file:
            csv.DictWriter(log_file, fieldnames=self.fieldnames).writeheader()
            log_file.flush()

    def write_epoch(self, record):
        with self.path.open("a", newline="", encoding="utf-8") as log_file:
            csv.DictWriter(log_file, fieldnames=self.fieldnames).writerow(record)
            log_file.flush()
