# Tutorial 07 — Dropout as Bayesian Approximation
## From Regularisation to Uncertainty Quantification in One Step

**University of Hertfordshire | MLNN Assignment 2025**  
**Colour theme:** Deep Teal (`#0D5C63`) / Warm Amber (`#D4A017`)  
**GitHub:** https://github.com/yourusername/ml-tutorials/tree/main/tutorial-07

---

## Overview

This tutorial demonstrates how a standard dropout neural network can produce **calibrated uncertainty estimates** at near-zero extra cost, by keeping dropout active at test time (MC Dropout). Topics covered:

- Dropout as regularisation: Bernoulli masking, thinned subnetworks
- Gal & Ghahramani (2016): the mathematical equivalence to Bayesian inference
- MC Dropout implementation in PyTorch (2-character change: `.eval()` → `.train()`)
- Uncertainty calibration on the real UCI Wine Quality dataset
- Choosing T (MC samples) and p (dropout rate) in practice
- Comparison with standard MLP, dropout MLP, and full Bayesian NN (MCMC)

---

## Files

| File | Description |
|------|-------------|
| `tutorial_07_dropout_bayesian.pdf` | Primary submission — tutorial PDF (<2000 words, 5 figures) |
| `tutorial_07_dropout_bayesian.docx` | Word source document |
| `tutorial_07_dropout_bayesian.ipynb` | Jupyter notebook — full runnable code, alt-text, references |
| `README.md` | This file |
| `LICENSE` | MIT Licence |
| `fig1_dropout_overview.png` | Dropout network diagram + MC Dropout distribution |
| `fig2_uncertainty_calibration.png` | Uncertainty vs error scatter + calibration curve |
| `fig3_bayesian_connection.png` | Weight posterior + 1D regression uncertainty |
| `fig4_practical_tuning.png` | T samples analysis + dropout rate bar chart |
| `fig5_method_comparison.png` | RMSE bar chart + accuracy–cost scatter |

---

## How to Run

### Requirements

```bash
pip install numpy matplotlib scipy jupyter
# For full PyTorch training (optional):
pip install torch torchvision
```

### Launch

```bash
jupyter notebook tutorial_07_dropout_bayesian.ipynb
```

Run all cells top to bottom (`Kernel → Restart & Run All`).  
All 5 figures regenerate and save as `.png` files.  
The UCI Wine Quality dataset is downloaded automatically from the UCI repository.  
If offline, a realistic simulation is used automatically.

---

## Key Implementation

The entire MC Dropout change is two lines:

```python
# Standard prediction (no uncertainty):
model.eval()
pred = model(x)

# MC Dropout prediction (with uncertainty):
model.train()   # <-- keeps dropout ACTIVE at test time
preds = torch.stack([model(x) for _ in range(T)])
mean, uncertainty = preds.mean(0), preds.std(0)
```

---

## Accessibility

- **Colourblind-safe palette** — deep teal (`#0D5C63`) and warm amber (`#D4A017`) distinguishable under deuteranopia, protanopia and tritanopia
- **Hatch patterns** on all bar charts (`//`, `xx`, `xxx`, `..`) — information never by colour alone
- **Distinct marker shapes** on scatter plots (circle, square, triangle, diamond, down-triangle)
- **Alt-text captions** printed below every figure cell in the notebook
- **Structured H1 → H2 heading hierarchy** for screen-reader navigation
- **High-contrast** dark (`#0A1628`) on light (`#FAFAF7`) — contrast ratio >13:1

---

## References

1. Gal, Y. and Ghahramani, Z. (2016) 'Dropout as a Bayesian approximation', ICML 2016. https://arxiv.org/abs/1506.02142
2. Srivastava, N. et al. (2014) 'Dropout: A simple way to prevent overfitting', JMLR 15(56). https://jmlr.org/papers/v15/srivastava14a.html
3. Kendall, A. and Gal, Y. (2017) 'What uncertainties do we need in Bayesian deep learning?', NeurIPS 30. https://arxiv.org/abs/1703.04977
4. Blundell, C. et al. (2015) 'Weight uncertainty in neural networks', ICML 2015. https://arxiv.org/abs/1505.05424
5. Cortez, P. et al. (2009) 'Modeling wine preferences from physicochemical properties', Decision Support Systems 47(4). https://archive.ics.uci.edu/ml/datasets/wine+quality

---

**Licence:** MIT — see `LICENSE`
