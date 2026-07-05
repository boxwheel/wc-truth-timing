# WC Surprising Truths: Goals & Timing

Layer-2 experiment lane for the World Cup "Surprising Truths" campaign.

## Claim

Minutes 76-90 are the World Cup's most crowded regulation-time scoring window: 579 of 2,649 regulation-time goals from 1930-2022 landed there (21.9%), well above the 16.7% equal-time baseline and still significant after guarding across six 15-minute buckets.

## Reproduce

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
mkdir -p data/raw data/piterfm
curl -L -H "Authorization: Bearer ${KAGGLE_API_TOKEN}" \
  -o /tmp/josh_wc.zip \
  https://www.kaggle.com/api/v1/datasets/download/joshfjelstul/world-cup-database
unzip -o /tmp/josh_wc.zip -d data/raw
curl -L -H "Authorization: Bearer ${KAGGLE_API_TOKEN}" \
  -o /tmp/piterfm.zip \
  https://www.kaggle.com/api/v1/datasets/download/piterfm/fifa-football-world-cup
unzip -o /tmp/piterfm.zip -d data/piterfm
.venv/bin/python scripts/analyze_timing.py
```

Outputs are written under `artifacts/`.
