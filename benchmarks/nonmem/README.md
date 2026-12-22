# NONMEM comparator inputs

These control streams compare the revised 100-subject Friberg–Karlsson model and the 32-subject reduced warfarin model with NONMEM. They use the same ten starting vectors and population bounds as the corresponding Julia fits, but retain NONMEM integration and minimization settings. A licensed installation of NONMEM is required; no part of the NONMEM installation is included.

- `friberg_karlsson/standard` and `friberg_karlsson/fast`: ten matched starts for each configuration. Use the `friberg_karlsson.csv` supplied in `../friberg_karlsson/data/` relative to this README. Standard and FAST are not counted as independent comparisons.
- `warfarin/standard`: ten matched starts for the revised (Emax = 1), additive-only PD model. Convert the public CSV to NONMEM format as shown below. The original public download is linked in [REPLAY.md](../../REPLAY.md).

From the code root, assuming the downloaded public CSV is at `data/warfarin_dat.csv`:

```sh
python benchmarks/nonmem/prepare_warfarin.py data/warfarin_dat.csv outputs/warfarin.csv
```

For each fit, copy the corresponding `start_XX.mod` and the model's CSV into a new, separate working directory. Keep the dataset basename used in the control stream: `friberg_karlsson.csv` or `warfarin.csv`. From that directory, run the installation's NONMEM launcher, for example `nmfe75 start_00.mod start_00.lst`. Inspect the listing for the minimization status; a saved terminal estimate does not imply successful minimization. Files such as `predictions.tab` are generated in the working directory, which is why starts must not share a working directory.

Native NONMEM objectives and common-evaluator OFVs are distinct. For a comparison on the same scale, hold each final population vector fixed and re-estimate the EBEs with the same value-only evaluator used for the corresponding Julia benchmark.
