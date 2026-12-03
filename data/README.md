# Data

Gzipped CSV. Read it without unpacking:

```python
import pandas as pd
df = pd.read_csv("data/malware/all_malware_families_data.csv.gz")
```

## What is here

| Path | Records | Classes | Unpacked | Here |
|---|---|---|---|---|
| `malware/all_malware_families_data.csv.gz` | 21,752 | 27 | 16 MB | 2.7 MB |
| `clean_dataset_distribution.csv` | — | 39 | 4 KB | 4 KB |

`malware/` is the LLM-PCAP-Malware collection: one static analysis report per sample,
rendered as text. It covers 26 malware families — Agenttesla, Cerber, DarkSide, Dharma,
Emotet, Formbook, Gandcrab, Gh0st, Glupteba, Guloader, LockBit, Maze, NanoCore, njRat,
Phobos, Qbot, Raccoon, RedLine, Remcos, REvil, Ryuk, Ragnar, Shade, Snake, Ursnif and
WannaCry — plus a Benign class of clean executables.

`clean_dataset_distribution.csv` gives the record count of each of the 39 classes in the
cleaned dataset.

## What is not here yet

The **LLM-PCAP-Network** rendering and the merged 80:10:10 splits are held back while the
redistribution terms are confirmed with the Edge-IIoTset authors. Edge-IIoTset is free for
academic research but reserves commercial use to its authors' permission, and publishing a
derivative openly is a different act from using one in a study. They will be added here, or
deposited on Zenodo, once that is settled.

Until then the pipeline is still reproducible: obtain Edge-IIoTset from
[10.21227/mbc1-1h68](https://doi.org/10.21227/mbc1-1h68) and run

```bash
python scripts/network_dataset.py   # render the captures as text
python scripts/merge_dataset.py     # join on the (text, domain, label) schema
python scripts/clean.py             # whitespace, malformed rows
python scripts/duplicate.py         # exact-duplicate removal, 18.4 per cent
python scripts/split.py             # stratified 80:10:10 with the leakage gate
```

That reproduces the 1,783,134-record dataset and the exact splits the paper reports on:
1,426,507 training, 178,313 validation and 178,314 test records.

## Schema

Every row carries `(text, domain, label)`. `text` holds the serialised record, `domain`
records which collection it came from, and `label` holds one of the 39 class names.
`domain` is present in the files but is never given to the model; it exists so the split
can be stratified on the joint domain and label key, and so per-domain error rates can be
recovered afterwards.

## Licensing

`malware/` derives from AU-PEMal-2025
([10.5281/zenodo.16924564](https://doi.org/10.5281/zenodo.16924564)), published under
CC BY 4.0 and MIT, and is redistributed here with attribution.

The network rendering derives from Edge-IIoTset
([10.21227/mbc1-1h68](https://doi.org/10.21227/mbc1-1h68)). See above.
