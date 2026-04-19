# Sweep Summary

| Rank | Preset | EER | FAR | FRR | BER | Entropy | Min-Entropy | Stability | Score |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | paper_100ep_batch64 | 0.0656 | 0.2216 | 0.0000 | 0.0288 | 0.7176 | 0.4152 | 0.9712 | 0.1695 |
| 2 | robust_noise_focus | 0.0297 | 0.3728 | 0.0000 | 0.0070 | 0.5559 | 0.2781 | 0.9930 | 0.2097 |
| 3 | high_entropy_bias | 0.0261 | 0.5960 | 0.0000 | 0.0062 | 0.3898 | 0.1951 | 0.9938 | 0.3033 |
| 4 | paper_strict_200ep | 0.1648 | 1.0000 | 0.0000 | 0.0066 | 0.0549 | 0.0302 | 0.9934 | 0.6268 |

## Best Preset Parameters

Best: **paper_100ep_batch64**

```json
{
  "lr": "1e-4",
  "batch-size": "64",
  "epochs": "2",
  "scheduler": "cosine_restart",
  "min-lr": "1e-6",
  "temperature": "1.0",
  "temperature-end": "10.0",
  "temp-anneal-epochs": "50",
  "lambda-supcon": "1.0",
  "lambda-entropy": "1.0",
  "lambda-stability": "0.5",
  "lambda-triplet": "0.5",
  "supcon-temp": "0.1",
  "triplet-margin": "0.5"
}
```