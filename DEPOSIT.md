# Minting the dataset DOI

`.zenodo.json` holds the metadata, ready to paste. Two things stop an assistant from
finishing this for you, and one of them is not a technicality.

## What I cannot do

**Create the Zenodo account.** It needs your email, a password and a confirmation link, or
sign-in through ORCID or GitHub. That is yours to do.

**Press publish.** A published Zenodo record is permanent by design. The DOI resolves
forever, the files cannot be withdrawn, and the most Zenodo will do afterwards is tombstone
the page — the record's existence stays on the public record. That is the point of a DOI,
and it is why the decision belongs to an author rather than an assistant.

## Settle the licence before you publish, not after

This is the part that matters, and it has been open since the data was first discussed.

`LLM-PCAP-Malware` derives from **AU-PEMal-2025**, which is CC BY 4.0 and MIT. Publishing a
derivative with attribution is fine.

`LLM-PCAP-Network` derives from **Edge-IIoTset**, which is free for academic research but
whose terms reserve commercial use to the dataset authors' permission. Putting it in a
private GitHub repository is not redistribution and raises nothing. **Publishing it on
Zenodo under CC BY 4.0 is redistribution**, and CC BY expressly permits commercial reuse —
which is the one thing the source terms withhold. Doing that and then discovering it was
not acceptable is not something a DOI lets you undo.

So, before publishing: email Dr Mohamed Amine Ferrag, describe the text rendering, and ask
whether depositing it openly is acceptable and under what licence. Most dataset authors
agree and welcome the citation. Until the answer arrives there are three safe options:

1. **Reserve the DOI without publishing.** Zenodo mints a reserved DOI on a draft record.
   You can cite it in the paper immediately and publish the record on acceptance.
2. **Deposit the malware collection only.** AU-PEMal-2025's licence already permits it.
3. **Restricted access.** Zenodo supports a record whose metadata and DOI are public while
   the files are released on request.

## What to upload

| File | Size | Status |
|---|---|---|
| `datasets/network/http_normal_traffic.csv` | 1.4 GB | the real gap; not on GitHub |
| `datasets/network/rtp_normal_traffic.csv` | 1.6 GB | the real gap; not on GitHub |
| `datasets/network/udp_normal_traffic.csv` | 1.6 GB | the real gap; not on GitHub |
| the nine attack-class files | 92 MB | already on GitHub, include anyway |
| `datasets/malware/all_malware_families_data.csv` | 16 MB | already on GitHub, include anyway |
| `train.csv`, `validation.csv`, `test.csv` | 691 MB | already on GitHub, include anyway |

About 5.2 GB in all, inside Zenodo's 50 GB limit. Deposit everything rather than only the
missing pieces: a record that reproduces the study on its own is worth more than one that
has to be assembled from two places, and GitHub repositories get renamed and deleted in a
way DOIs do not.

Upload the three large files individually rather than as one archive, so a reader can take
only the class they need.

## Steps

1. Sign in at zenodo.org, choose New upload, set the type to Dataset.
2. Paste the fields from `.zenodo.json` — title, description, creators, keywords.
3. Under Related identifiers add both source DOIs with the relation **is derived from**:
   `10.5281/zenodo.16924564` and `10.21227/mbc1-1h68`.
4. Set the licence to whatever the Edge-IIoTset authors agree to. Leave it unset while the
   answer is pending.
5. Click **Reserve DOI** and stop there until the paper is accepted and the licence is
   settled.

## Then update three things

- The paper's Data availability statement: name the DOI instead of "available from the
  corresponding author on reasonable request", which reviewers increasingly refuse.
- `CITATION.cff`: `repository-code` still reads `https://github.com/USERNAME/ethad`.
- `README.md` and `data/README.md`: point the "what is not here" rows at the DOI.
