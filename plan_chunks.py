"""Split a date range into chunks and print a GitHub Actions matrix."""
import datetime as dt
import json
import os

start = dt.date.fromisoformat(os.environ["START"].strip())
end = dt.date.fromisoformat(os.environ["END"].strip())
step = int(os.environ["CHUNK"].strip())

include = []
while start <= end:
    chunk_end = min(start + dt.timedelta(days=step - 1), end)
    include.append({"start": start.isoformat(), "end": chunk_end.isoformat()})
    start = chunk_end + dt.timedelta(days=1)

line = "matrix=" + json.dumps({"include": include})
print(line)
with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
    fh.write(line + "\n")
