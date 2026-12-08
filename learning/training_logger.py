import csv
import json


class TrainingLogger:
    def __init__(self, path, metadata, fieldnames):
        self.path = path
        self.fieldnames = fieldnames
        with self.path.open("w", newline="", encoding="utf-8") as log_file:
            log_file.write("# " + json.dumps(metadata, sort_keys=True) + "\n")
            csv.DictWriter(log_file, fieldnames=self.fieldnames).writeheader()
            log_file.flush()

    def write_epoch(self, record):
        with self.path.open("a", newline="", encoding="utf-8") as log_file:
            csv.DictWriter(log_file, fieldnames=self.fieldnames).writerow(record)
            log_file.flush()
