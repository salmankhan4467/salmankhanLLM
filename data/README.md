# Data

Everything here is gzipped CSV. Read it without unpacking:

```python
import pandas as pd
df = pd.read_csv("data/splits/train.csv.gz")          # pandas handles .gz directly
```

or unpack the lot with `gunzip -r data/`.

## What is here

| Path | Rows | Unpacked | Here |
|---|---|---|---|
| `malware/all_malware_families_data.csv.gz` | 21,752 | 16 MB | 2.7 MB |
| `network/backdoor_attack_data.csv.gz` | — | 4.1 MB | 1.6 MB |
| `network/ddos_http_flood_attack_data.csv.gz` | — | 34 MB | 3.2 MB |
| `network/mitm_attack_data.csv.gz` | — | 52 KB | 2.1 KB |
| `network/os_fingerprinting_attack.csv.gz` | — | 56 KB | 3.6 KB |
| `network/port_scanning_attack_data.csv.gz` | — | 4.4 MB | 314 KB |
| `network/ransomware_attack_data.csv.gz` | — | 5.6 MB | 1.8 MB |
| `network/sql_injection_attack_data.csv.gz` | — | 16 MB | 937 KB |
| `network/uploading_attack_data.csv.gz` | — | 12 MB | 1.7 MB |
| `network/xss_attack_data.csv.gz` | — | 4.0 MB | 213 KB |
| `splits/train.csv.gz` | 1,426,507 | 552 MB | 91 MB |
| `splits/validation.csv.gz` | 178,313 | 70 MB | 12 MB |
| `splits/test.csv.gz` | 178,314 | 70 MB | 12 MB |
| `clean_dataset_distribution.csv` | 39 | 4 KB | 4 KB |

All nine network **attack** classes are here, the complete malware collection is here, and
the three splits the paper reports on are here. The splits carry a `(text, domain, label)` schema:
`text` holds the serialised record, `domain` records which collection it came from,
and `label` holds one of the 39 class names. `domain` is present in the file but is
never given to the model; it exists so the split can be stratified on the joint
domain and label key, and so per-domain error rates can be recovered afterwards.

## What is not here, and why

GitHub refuses any single file over 100 MB. These stay out:

| File | Unpacked | Gzipped | Why not |
|---|---|---|---|
| `http_normal_traffic.csv` | 1.4 GB | ~230 MB | over the limit even compressed |
| `rtp_normal_traffic.csv` | 1.6 GB | ~262 MB | over the limit even compressed |
| `udp_normal_traffic.csv` | 1.6 GB | ~262 MB | over the limit even compressed |
| `network_text.csv` | 760 MB | ~125 MB | over the limit; rebuildable |
| `cybersecurity_text.csv` | 776 MB | ~127 MB | over the limit; rebuildable |
| `cybersecurity_text_clean.csv` | 691 MB | ~113 MB | over the limit; rebuildable |

The last three are **intermediates**: `scripts/network_dataset.py`, `merge_dataset.py`,
`clean.py` and `duplicate.py` regenerate them from the per-class files. Nothing is lost by
their absence.

The three normal-traffic captures are **source data** and are genuinely missing. They hold
1,937,276 of the 2,163,977 network records — the Normal_HTTP, Normal_RTP and Normal_UDP
classes. Without them the splits in `splits/` can be used directly, but the pipeline cannot
be re-run end to end from this repository alone. They belong in a Zenodo deposit, which allows 50 GB per record and issues a DOI.

## Licensing

`malware/` derives from AU-PEMal-2025 (CC BY 4.0 / MIT) — redistributable with attribution.

`network/` and `splits/` derive from Edge-IIoTset, which is free for academic research but
reserves commercial use to the dataset authors' permission. **This repository is private.**
Holding the data here is not redistribution. Before making the repository public, confirm
with the Edge-IIoTset authors that publishing a derivative is acceptable, or remove
`network/` and `splits/` from the public version and point to Zenodo instead.
