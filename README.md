# FOCEI derivative benchmarks

Julia implementations of Implicit AD, 1-Step AD, Full AD, sensitivity ODEs, and finite differences for first-order conditional estimation with interaction.

The paper compares these methods on a simulated 100-subject Friberg–Karlsson PK–myelosuppression dataset and the public warfarin PK/PD dataset. Each method uses the same ten starting vectors within a model.

Start with [REPLAY.md](REPLAY.md) for installation, run commands, and output columns. The [benchmarks](benchmarks/) directory contains the final Julia fits, the simulated data and matched starts, and the archived EBE-iteration comparison. The root-level scripts are retained for earlier model configurations.

[NONMEM comparator inputs](benchmarks/nonmem/README.md) include ten Friberg–Karlsson Standard starts, ten FAST starts, and ten warfarin Standard starts, with instructions to recreate the warfarin input from the public dataset. A licensed NONMEM installation is needed only for those comparators.

See [LICENSE](LICENSE) for the code terms. The public warfarin data are provided by the University of Auckland and are downloaded separately.
