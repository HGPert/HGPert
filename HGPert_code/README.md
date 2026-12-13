# HGPert A375 example

This small package contains the original HGPert model used for the A375-only experiment, the required runtime dependencies and one real A375 example. It retains the 978 L1000 landmark genes, the original gene and chemical priors, the perturbation and output-gene graphs, the shared decoder and the training loss.

## Run the example

From the package directory in the configured Python environment, run:

```bash
python -B run_example.py
```

The example trains for one epoch on CPU and predicts the two held-out A375 profiles. Use `--device cuda:0` for an available CUDA device or `--output outputs/second_run` for a new run.

## Install on Linux x86-64

Create a Python 3.10 environment, then run:

```bash
python -m pip install -r requirements.txt
python -B run_example.py
```

The dependency pins follow the archived PyTorch 2.4.0, CUDA 12.1 and PyG 2.6.1 environment. The CPU example was verified with these library versions.

## Included example

The example uses six real profiles from six QC-repaired A375 conditions, with one genetic and one chemical profile in each of train, validation and test. The profiles stay in their original splits and each profile retains its recorded matched-control expression. `example/source.json` records the selection and source checksums. The one-epoch run demonstrates that the model runs. Reported manuscript metrics use the full original A375 experiment.

`model/train_hgpert.py` comes from the frozen A375 trainer. Its dependency path was made relative and an initialization hook applies the same batch-correct output-gene graph patch used in the archived training run. The optimizer, decoder and loss remain the original implementation. `config.json` records the original A375 settings. The demo uses smaller batches and one epoch by default.

The run writes `model.pt`, `final_eval_summary.json` and `test_predictions.npz` under `outputs/a375_example/`. Predictions include absolute expression, expression changes relative to paired controls, and the corresponding sample, condition and gene identifiers.

The source profiles are LINCS L1000 Level 3 beta data. See the [Expanded CMap LINCS Resource 2020](https://clue.io/data/project/5fb7d248c1f885001161d6c8). The bundled GEARS notice covers that upstream component. HGPert author and license metadata remain pending author confirmation.
