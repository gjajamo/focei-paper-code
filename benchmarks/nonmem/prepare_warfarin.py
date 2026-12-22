"""Convert the public teaching dataset to the NONMEM benchmark input."""

import argparse
from collections import Counter
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.source.open(encoding="ascii", newline="") as stream:
        rows = list(csv.DictReader(stream))
    subjects = set(sorted({int(row["id"]) for row in rows})[:32])
    records = []
    for row in rows:
        sid = int(row["id"])
        if sid not in subjects:
            continue
        event, endpoint = int(row["evid"]), int(row["dvid"])
        if event == 1:
            if float(row["time"]) != 0 or float(row["amt"]) <= 0:
                raise ValueError(f"Expected a positive oral dose at time zero for subject {sid}")
            records.append((sid, row["time"], 0, row["amt"], 1, 1, 1, 0))
        elif event == 0 and endpoint in (1, 2):
            records.append((sid, row["time"], row["dv"], 0, 0, 0, endpoint + 1, endpoint))
    counts = Counter((record[4], record[7]) for record in records)
    doses = Counter(record[0] for record in records if record[4] == 1)
    if len(subjects) != 32 or doses != Counter({sid: 1 for sid in subjects}):
        raise ValueError("Expected one oral dose for each of 32 subjects")
    if counts != {(1, 0): 32, (0, 1): 251, (0, 2): 232}:
        raise ValueError(f"Unexpected record counts: {counts}")
    records.sort(key=lambda r: (r[0], float(r[1]), -r[4]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="ascii", newline="") as stream:
        stream.write("@ID,TIME,DV,AMT,EVID,MDV,CMT,DVID\n")
        csv.writer(stream, lineterminator="\n").writerows(records)


if __name__ == "__main__":
    main()
