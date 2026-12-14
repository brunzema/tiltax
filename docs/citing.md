# Citing tiltax

If you use tiltax in published work, please cite the package and Botev's paper, whose method it implements. For the
truncated Student-t, please also cite Botev and L'Ecuyer (2015).

```bibtex
@software{tiltax,
  title   = {tiltax: Exact samples, probabilities and gradients for truncated multivariate normal and Student-t
             distributions in JAX},
  author  = {Brunzema, Paul},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/brunzema/tiltax}
}

@article{botev2017normal,
  title   = {The normal law under linear restrictions: simulation and estimation via minimax tilting},
  author  = {Botev, Zdravko I.},
  journal = {Journal of the Royal Statistical Society Series B: Statistical Methodology},
  volume  = {79},
  number  = {1},
  pages   = {125--148},
  year    = {2017},
  doi     = {10.1111/rssb.12162}
}

@inproceedings{botev2015efficient,
  title     = {Efficient probability estimation and simulation of the truncated multivariate {Student-t}
               distribution},
  author    = {Botev, Zdravko I. and L'Ecuyer, Pierre},
  booktitle = {Proceedings of the 2015 Winter Simulation Conference},
  pages     = {380--391},
  year      = {2015},
  doi       = {10.1109/WSC.2015.7408180}
}
```

The repository contains the same metadata in
[`CITATION.cff`](https://github.com/brunzema/tiltax/blob/main/CITATION.cff), from which GitHub offers "Cite this
repository". A report describing the design and its evaluation is in
[`docs/report/tiltax.pdf`](https://github.com/brunzema/tiltax/blob/main/docs/report/tiltax.pdf).
