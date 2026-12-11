# Data for the Multi-Stocks experiment

The SBTS generator and discriminator are the official implementation of Alouadi, Barreau, Carlier, and Pham:

https://github.com/alexouadi/SBTS

Their source code is not included here. These files are the inputs and baseline numbers used by our scripts:

- `X_stock.pt`: real Multi-Stocks trajectories
- `X_stock_sbts.pt`: synthetic trajectories saved from the Stock Dataset section of their notebook `experiments_demo.ipynb`, run as written
- `sbts_multistock_splits_seed987_neval20.npz`: the 20 train/test splits
- `stock_sbts_metrics.csv`: accuracy of their GRU discriminator on these splits

`main_nn_stock.py` reads the first three files. `compare_nnplugin_vs_sbts.ipynb` also reads the csv. To regenerate the synthetic trajectories, clone their repository and run that notebook cell.
