"""Train the original HGPert model on the bundled A375 example and predict the test set."""

import argparse
import json
import os
from pathlib import Path
import random

for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(variable, '2')

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
from model import train_hgpert
from model.output_gene_graph import install_batch_correct_output_graph
INPUTS = ('gears_data_root', 'dataset_path', 'unified_nodes_csv', 'rel_graph_pt', 'gene_graph_pt',
          'split_dict_path', 'v4c_dir', 'v6_gene2vec_matrix_npy', 'v6_gene2vec_mask_npy')


def export_predictions(runtime, output):
    model, loader, device, genes, data = runtime
    checkpoint = torch.load(output / 'model.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint, strict=True)
    model.eval()
    prediction, control, observed = [], [], []
    conditions, samples = [], []
    with torch.no_grad():
        for batch in loader:
            batch = train_hgpert.batch_to_device(batch, device)
            result = model(batch)
            if isinstance(result, tuple):
                result = result[0]
            for tensors, result_tensor, name in ((prediction, result, 'prediction'), (control, batch.x, 'paired control'),
                                                 (observed, batch.y, 'observation')):
                matrix = train_hgpert.to_sample_gene_matrix(result_tensor, genes, name)
                if not torch.isfinite(matrix).all():
                    raise RuntimeError(f'Non-finite values in {name}')
                tensors.append(matrix.cpu().numpy())
            conditions.extend(train_hgpert.get_conditions_from_batch(batch))
            samples.extend(map(str, batch.sample_id))

    pred, ctrl, true = (np.vstack(values) for values in (prediction, control, observed))
    meta = data.adata.obs.set_index('sample_id')
    expected = set(meta.index[meta['split'].astype(str) == 'test'].astype(str))
    if set(samples) != expected or len(samples) != len(expected):
        raise RuntimeError('Prediction sample IDs do not match the held-out example')
    match = meta.loc[samples]
    if match.condition.astype(str).tolist() != conditions or not (pred.shape == true.shape == ctrl.shape):
        raise RuntimeError('Prediction and example metadata do not align')
    branches = match.source.astype(str).to_numpy(dtype=str)
    np.savez_compressed(output / 'test_predictions.npz',
                        sample_id=np.asarray(samples, dtype=str), condition=np.asarray(conditions, dtype=str),
                        branch=branches, gene_id=data.adata.var_names.to_numpy(dtype=str),
                        gene_symbol=data.adata.var['gene_name'].astype(str).to_numpy(dtype=str),
                        predicted_expression=pred, observed_expression=true,
                        paired_control=ctrl, predicted_delta=pred - ctrl)
    return {'prediction_shape': list(pred.shape), 'test_gene_profiles': int(np.sum(branches == 'gene')),
            'test_drug_profiles': int(np.sum(branches == 'drug'))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu', help='cpu or a CUDA device such as cuda:0')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/a375_example')
    options = parser.parse_args()
    if options.epochs < 1:
        parser.error('--epochs must be at least one')
    requested_device = torch.device(options.device)
    if requested_device.type not in ('cpu', 'cuda'):
        parser.error('--device must be cpu or CUDA')
    if requested_device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('The chosen CUDA device is unavailable')

    train_args = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    for name in INPUTS:
        path = ROOT / train_args[name]
        if not path.exists():
            raise FileNotFoundError(path)
        train_args[name] = str(path)
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    train_args.update(out_dir=str(output), device=str(requested_device), epochs=options.epochs,
                      batch_size=2, test_batch_size=2, log_every=1)
    seed = train_args['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    if requested_device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    runtime = []

    def attach_output_graph(model, test_loader, trained_device, num_genes, pert_data):
        install_batch_correct_output_graph(model)
        runtime[:] = (model, test_loader, trained_device, num_genes, pert_data)

    train_hgpert.main(argparse.Namespace(**train_args), before_training=attach_output_graph)
    summary = {'status': 'PASS', 'cell_line': 'A375', 'device': str(requested_device), 'epochs_requested': options.epochs,
               'seed': seed, 'torch': torch.__version__, **export_predictions(runtime, output)}
    (output / 'example_complete.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'PASS: A375 model trained and predicted {summary["prediction_shape"]} in {output}')


if __name__ == '__main__':
    main()
