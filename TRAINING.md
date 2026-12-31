# Training

**The Windows box is not needed for this project.**

The design is frozen pretrained features plus linear probes on about 3,000 cases (D-001).
Feature extraction is one forward pass per image and the probes are seconds of CPU. All of it
runs on the M3 Mac, through `scripts/heavy.py` so it queues behind the sibling projects:

```
conda run --no-capture-output -n ceo_stim python scripts/heavy.py \
    python -m skin_tone_labels.features --backbone <name>
```

If a session ever decides full fine-tuning is needed, that is a new decision row in
`DECISIONS.md` and this file gets the one command to run after `git pull` on the Windows box
(RTX 5070, 12 GB; RTX 5060, 8 GB; separate cards, so size for one).
