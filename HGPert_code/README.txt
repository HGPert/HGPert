Item title
HGPert source code and A375 demonstration

Description
This archive contains the HGPert model, its software dependency list, and a six-profile example selected from the QC-repaired A375 experiment. The example comes from the Expanded CMap LINCS Resource 2020, beta Level 3, with the original matched controls and landmark-gene order. The original source is https://clue.io/data/CMap2020. The included source record describes the selection and archived checksums.

Version notes and installation instructions are in README.md. Running python -B run_example.py trains the model on the example for one CPU epoch and exports predictions for two held-out profiles over 978 landmark genes. Reproducing the manuscript results requires the full experiment inputs and frozen partitions, which are separate from this demonstration.
