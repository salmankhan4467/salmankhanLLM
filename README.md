# ETHAD — Efficient Transformer for Hybrid Attack Detection

Code and evaluation output for *ETHAD: evaluating compact transformer encoders for hybrid
malware and network intrusion detection on resource-constrained systems*.

Five pretrained encoders are fine-tuned on a single 39-class dataset that merges malware
analysis reports with network traffic records, under one identical training protocol, so
that any difference in performance is attributable to the encoder alone.

## Results

On a held-out test split of 178,314 records, used once:

| Model | Parameters | Accuracy | Macro-F1 | Weighted-F1 | Classes at zero F1 |
|---|---|---|---|---|---|
| BERT-base | 109,512,231 | 0.98316 | 0.8984 | 0.9801 | 2 |
| DistilBERT | 66,983,463 | 0.99773 | **0.9953** | 0.9978 | 0 |
| MiniLM-L12 | 33,375,015 | 0.99232 | 0.7065 | 0.9922 | **7** |
| TinyBERT | 14,362,455 | **0.99780** | 0.9943 | 0.9978 | 0 |
| ALBERT-base | 11,713,575 | 0.99548 | 0.9879 | 0.9956 | 0 |

Two findings are worth stating up front.

**Parameter count does not predict macro-averaged performance.** TinyBERT at 14.4M
parameters reaches a higher accuracy and a higher macro-F1 than BERT-base at 109.5M, using
one eighteenth of the training FLOPs and running 2.24 times faster at inference.

**Accuracy hides failure on the tail.** MiniLM-L12 reaches 99.23 per cent accuracy and
scores zero F1 on seven malware families — Cerber, Gandcrab, Guloader, Maze, Qbot, REvil
and Ragnar. Neither accuracy nor a loss curve shows this. The collapse count in
`results/*/classification_report.csv` does.

## What is in this repository

```
scripts/     dataset construction, cleaning, splitting, training and prediction
results/     per-model evaluation output: metrics, classification reports,
             confusion matrices, test-set class distributions
figures/     figures from the paper
data/        the malware collection, gzipped; see data/README.md
```

Everything here is small and plain text. The datasets and the trained model weights are
**not** in this repository; see below.

## Data and model weights

| Artefact | Size | Where |
|---|---|---|
| Source collections | — | public, see Licensing |
| LLM-PCAP text renderings | 5.3 GB | not yet deposited |
| Trained checkpoints | 6.7 GB | not yet deposited |

Both exceed what GitHub is built for: the hard limit is 100 MB per file, and Git LFS gives
1 GB of free storage. Zenodo (50 GB per record, issues a DOI) suits the datasets, and the
Hugging Face Hub suits the weights. `scripts/` rebuilds the text renderings from the source
collections, so the pipeline is reproducible from public inputs alone.

## Reproducing

```bash
pip install -r requirements.txt
python scripts/malware_dataset.py      # render AU-PEMal-2025 as text
python scripts/network_dataset.py      # render Edge-IIoTset as text
python scripts/merge_dataset.py        # one (text, domain, label) schema
python scripts/clean.py                # whitespace, malformed rows
python scripts/duplicate.py            # exact-duplicate removal, 18.4 per cent
python scripts/split.py                # stratified 80:10:10 with the leakage gate
python scripts/train_test_tinybert.py  # one per encoder
```

Training ran for 3 epochs, AdamW, learning rate 2e-5 with 10 per cent warmup, weight decay
0.01, batch size 8, FP16, maximum length 512, seed 42 — identical for all five encoders.
That is 534,942 optimisation steps per model. A CUDA GPU is required; the scripts fall back
to FP32 on CPU but a full run is impractical there.

## Licensing

The code in `scripts/` is released under the MIT licence (`LICENSE`).

The data is a different matter, and the position is **not** the same for both sources.

**AU-PEMal-2025** (Hussain, Zenodo, [10.5281/zenodo.16924564](https://doi.org/10.5281/zenodo.16924564))
is published under CC BY 4.0 and MIT. A derivative may be redistributed with attribution.

**Edge-IIoTset** (Ferrag et al., IEEE DataPort, [10.21227/mbc1-1h68](https://doi.org/10.21227/mbc1-1h68))
is free for academic research, but its terms reserve commercial use to the authors'
permission. Before publishing the LLM-PCAP-Network rendering anywhere, confirm with the
dataset's lead author that redistributing a derivative is acceptable and under what terms.
Until that is settled, this repository ships the code that rebuilds it rather than the data
itself.

## Depositing the rest

The three normal-traffic captures (4.6 GB) and the trained checkpoints (6.7 GB) are
too large for GitHub. Zenodo takes 50 GB per record and issues a DOI, which is what
the paper's data availability statement should cite; the Hugging Face Hub suits the
weights. Reserve the Zenodo DOI now if you like — the record can stay closed until
the paper is accepted.

## Citation

See `CITATION.cff`. Please also cite the two source collections.
