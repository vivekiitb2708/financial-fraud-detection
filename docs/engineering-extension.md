# Add validation-only cost sensitivity and gradient boosting experiment

Run python cost_sensitivity.py --output sensitivity.json to compare three model families and assumed false-negative costs. The exact threshold sweep uses only validation labels; held-out metrics are calculated after selection. The full experiment has not been run as part of this draft and no results are claimed. Personal exercise: run it and explain why the selected model and alert burden can change with the cost ratio.

AI-assisted draft; validation and ownership exercise pending. Run existing unittest discovery. No new empirical results claimed.
