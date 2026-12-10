# Encoder Language Models for Zero-Shot Recommender Systems: Cross-Domain and Cross-Lingual Evaluation

[![DOI](https://img.shields.io/badge/DOI-10.3390%2Fcomputers15090639-blue)](https://doi.org/10.3390/computers15090639)
<!-- arXiv badge: uncomment and fill in the ID once the preprint is posted
[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
-->

Code accompanying the article:

> Müller, P., Walek, B., & Farana, R. (2026). Encoder Language Models for Zero-Shot Recommender Systems: Cross-Domain and Cross-Lingual Evaluation. *Computers*, 15(9), 639. https://doi.org/10.3390/computers15090639

## Citation

If you use this code, please cite the article:

```bibtex
@article{muller2026encoder,
  author    = {M{\"u}ller, Patrik and Walek, Bogdan and Farana, Radim},
  title     = {Encoder Language Models for Zero-Shot Recommender Systems: Cross-Domain and Cross-Lingual Evaluation},
  journal   = {Computers},
  volume    = {15},
  number    = {9},
  pages     = {639},
  year      = {2026},
  publisher = {MDPI},
  doi       = {10.3390/computers15090639}
}
```

GitHub's "Cite this repository" button (from `CITATION.cff`) gives the same reference.

## Contents

| File | Purpose |
|---|---|
| `run_evaluations_unified.py` | Runs the evaluations |
| `mind_dataset_loader.py` | Loader for the MIND dataset |
| `movielens_dataset_loader.py` | Loader for the MovieLens dataset |
| `Experimental results.xlsx` | Experimental results |

## Data

MIND and MovieLens are public and must be downloaded from their original sources under their own terms. For what can and cannot be shared from the Czech news dataset, see [DATA.md](DATA.md).

## License

See [LICENSE](LICENSE).
