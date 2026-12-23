# Physics-informed neural networks for boundary-layer flows

Code and notebooks for the PhD research of **Qazi Hamid** (Department of Mathematics, COMSATS University Islamabad), supervised by Prof. Dr. Shams Ul Islam.

The project solves classical boundary-layer problems for Newtonian and non-Newtonian fluids with physics-informed neural networks (PINNs), and checks every network result against independent classical solvers.

## Run in the browser (no installation)

Click **Colab** or **Kaggle** next to any notebook. Every notebook is self-contained: it needs only NumPy, SciPy, PyTorch and Matplotlib, which are preinstalled on both platforms. A free CPU runtime is enough; no GPU is needed. Run all cells from the top.

### Paper 1: Newtonian boundary layers (forced, natural and mixed convection)

| notebook | time on a free CPU | | |
|---|---|---|---|
| Notebook 1: classical solvers (collocation, shooting, Keller box), mesh refinement | ~1 min | [Colab](https://colab.research.google.com/github/QAZIHAMID123/PINN-boundary-layers/blob/main/paper1_newtonian/notebooks/Paper1_Notebook1_Classical_Solvers.ipynb) | [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/QAZIHAMID123/PINN-boundary-layers/blob/main/paper1_newtonian/notebooks/Paper1_Notebook1_Classical_Solvers.ipynb) |
| Notebook 2: the physics-informed network, all three regimes | 10–30 min per regime | [Colab](https://colab.research.google.com/github/QAZIHAMID123/PINN-boundary-layers/blob/main/paper1_newtonian/notebooks/Paper1_Notebook2_PINN.ipynb) | [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/QAZIHAMID123/PINN-boundary-layers/blob/main/paper1_newtonian/notebooks/Paper1_Notebook2_PINN.ipynb) |
| Forced convection (Blasius), all methods, with figures | 10–30 min | [Colab](https://colab.research.google.com/github/QAZIHAMID123/PINN-boundary-layers/blob/main/paper1_newtonian/notebooks/ForcedConvection_AllMethods.ipynb) | [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/QAZIHAMID123/PINN-boundary-layers/blob/main/paper1_newtonian/notebooks/ForcedConvection_AllMethods.ipynb) |
| Natural convection (Ostrach), all methods, with figures | 10–30 min | [Colab](https://colab.research.google.com/github/QAZIHAMID123/PINN-boundary-layers/blob/main/paper1_newtonian/notebooks/NaturalConvection_AllMethods.ipynb) | [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/QAZIHAMID123/PINN-boundary-layers/blob/main/paper1_newtonian/notebooks/NaturalConvection_AllMethods.ipynb) |
| Mixed convection (convective wall), all methods, with figures | 10–30 min | [Colab](https://colab.research.google.com/github/QAZIHAMID123/PINN-boundary-layers/blob/main/paper1_newtonian/notebooks/MixedConvection_AllMethods.ipynb) | [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/QAZIHAMID123/PINN-boundary-layers/blob/main/paper1_newtonian/notebooks/MixedConvection_AllMethods.ipynb) |

### Paper 2: Maxwell (UCM) fluid over a stretching sheet

| notebook | time on a free CPU | | |
|---|---|---|---|
| Notebook 1: classical checks, exact solutions, second solution | ~1 min | [Colab](https://colab.research.google.com/github/QAZIHAMID123/PINN-boundary-layers/blob/main/paper2_maxwell/notebooks/Paper2_Notebook1_Classical_Checks.ipynb) | [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/QAZIHAMID123/PINN-boundary-layers/blob/main/paper2_maxwell/notebooks/Paper2_Notebook1_Classical_Checks.ipynb) |
| Notebook 2: the physics-informed network | 10–30 min per case | [Colab](https://colab.research.google.com/github/QAZIHAMID123/PINN-boundary-layers/blob/main/paper2_maxwell/notebooks/Paper2_Notebook2_PINN.ipynb) | [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/QAZIHAMID123/PINN-boundary-layers/blob/main/paper2_maxwell/notebooks/Paper2_Notebook2_PINN.ipynb) |
| Network against four classical solvers, with figures | 10–30 min | [Colab](https://colab.research.google.com/github/QAZIHAMID123/PINN-boundary-layers/blob/main/paper2_maxwell/notebooks/Maxwell_UCM_PINN_vs_FourSolvers_StretchingSheet.ipynb) | [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/QAZIHAMID123/PINN-boundary-layers/blob/main/paper2_maxwell/notebooks/Maxwell_UCM_PINN_vs_FourSolvers_StretchingSheet.ipynb) |

### Paper 3: Micropolar fluid, non-similar mixed convection

| notebook | time on a free CPU | | |
|---|---|---|---|
| Network against the marched Keller-box solution | 10–30 min per case | [Colab](https://colab.research.google.com/github/QAZIHAMID123/PINN-boundary-layers/blob/main/paper3_micropolar/notebooks/MicropolarMixedConvection_PINN_vs_KellerBox.ipynb) | [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/QAZIHAMID123/PINN-boundary-layers/blob/main/paper3_micropolar/notebooks/MicropolarMixedConvection_PINN_vs_KellerBox.ipynb) |

## Repository layout

```
paper1_newtonian/   code/ (solvers, network, ablations, extra studies)   notebooks/
paper2_maxwell/     code/ (solvers, network, long-domain and beyond-beta=1 studies)   notebooks/
paper3_micropolar/  code/ (marched Keller box, network)   notebooks/
```

The `code/` folders hold the scripts that produced the numbers in each paper; the `.pkl` and `.json` files are the stored results.

## Run locally

```bash
git clone https://github.com/QAZIHAMID123/PINN-boundary-layers.git
cd PINN-boundary-layers
pip install -r requirements.txt
```

Then open any notebook with Jupyter, or run the scripts in a `code/` folder with Python 3.10 or newer.

## Citation

If you use this code, please cite the corresponding paper (details will be added on publication) and the archived copy on Zenodo, https://doi.org/10.5281/zenodo.25384452 (Paper 1).

## License

MIT; see `LICENSE`.
