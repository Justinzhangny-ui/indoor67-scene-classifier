# MIT Indoor67 Scene Classifier (EVA02-Base)

Image classifier for the 67 indoor scene categories of MIT Indoor67, built for the Duke Applied Machine Learning (DAML) AI Training Program Fall 2026 Kaggle challenge.

**Result:** 91.0% accuracy on the competition's private leaderboard (89.3% public).

**Team 24:** Justin Zhang (project lead), Eileen Zhang, Krishna Kasuganti, Patrick Liu, Rhea Nirmal

## Method
- **Backbone:** timm `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k`, pretrained only on ImageNet-22k/1k (masked image modeling, then supervised fine-tuning). No Places, SUN or Indoor67 weights, no external labeled data, no test labeling.
- **Validation:** stratified 85/15 split of the labeled training images (4,527 train / 800 val), `random_state=42`.
- **Training:** 448×448 input; augmentation is RandomResizedCrop(0.35–1.0), horizontal flip, RandAugment(2, 9) and RandomErasing(0.25). AdamW (lr 4e-5, weight decay 0.05) with a OneCycle schedule (10% warmup), batch size 16, 10 epochs, label smoothing 0.1, fp16 autocast and gradient clipping at 1.0.
- **Inference:** center crop at 448, averaged with a horizontal flip (test-time augmentation).
- **Final model:** the same recipe retrained on all 5,327 labeled images.

## Experiments (validation accuracy on 800 held-out images, with flip TTA)
| Experiment | Val acc |
|---|---|
| 1. Baseline: frozen backbone + linear head (2 epochs, lr 1e-3) | 0.9025 |
| 2. Full fine-tune, 10 epochs (epochs 2/4/6/8/10: 0.771 / 0.846 / 0.883 / 0.896 / 0.900) | 0.9000 |
| Final: refit of Experiment 2 on all training data | 0.893 public / 0.910 private leaderboard |

The full fine-tune did not beat the linear probe on this split; the strong pretrained features already separate most classes. A natural next step is an ensemble of the probe and the fine-tuned model, or a longer linear probe.

## Reproduce
Environment: Kaggle Python image (Python 3.13, torch 2.11.0+cu130, timm 1.0.30), GPU T4, Internet on.

1. Attach the competition data and run `python solution.py`. It finds the data under `/kaggle/input/**/train.csv` and writes outputs to `/kaggle/working`. Seed 42 throughout; retraining is stochastic, so weights won't match bit-for-bit.
2. Inference only: run `solution.py` up to the definition of `predict`, then load trained weights:
   ```python
   m = timm.create_model(CFG['model'], pretrained=False, num_classes=67).to('cuda')
   m.load_state_dict(torch.load('submission_weights.pt', map_location='cuda'))
   ```
   and call `write_sub(m, 'submission')`. Trained weights (~330 MB) are not included in this repository.

## Sources
- timm (Apache-2.0): https://github.com/huggingface/pytorch-image-models
- EVA02 weights: `timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` on the Hugging Face Hub
- PyTorch, torchvision, scikit-learn and pandas from the Kaggle image. No other borrowed code.

## AI-assistance disclosure
The training and inference code was produced with Claude (Anthropic) under Justin Zhang's direction. The team reviewed the code and can explain it.
