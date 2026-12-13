"""Batch-correct output gene graph used in the original A375 run."""

def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def install_batch_correct_output_graph(model):
    """The output-gene tokens are identical across samples before graph propagation.

    Compute the existing SGConv on the one G-node graph, then broadcast to B
    samples. This is equivalent to B disjoint copies with shared parameters.
    It corrects both legacy GEARS forward and the all-branch decoder encoder.
    No parameter keys/shapes or optimizer groups are changed.
    """
    import torch
    from types import MethodType
    num_genes = int(model.num_genes)
    count = 0
    for layer in model.layers_emb_pos:
        require(not getattr(layer, 'cached', False), 'Unexpected cached output graph layer')
        if hasattr(layer, '_a375_original_forward'):
            continue
        layer._a375_original_forward = layer.forward
        layer._a375_validated_repeated_input = False

        def forward(this, x, edge_index, edge_weight=None):
            require(x.ndim == 2 and x.shape[0] % num_genes == 0, 'Invalid repeated gene token shape')
            require(edge_index.numel() == 0 or int(edge_index.max()) < num_genes, 'Output graph endpoint out of range')
            batch = x.shape[0] // num_genes
            if batch > 1 and not this._a375_validated_repeated_input:
                require(torch.equal(x, x[:num_genes].repeat(batch, 1)),
                        'Cannot share propagation: pre-graph tokens depend on sample')
                this._a375_validated_repeated_input = True
            y = this._a375_original_forward(x[:num_genes], edge_index, edge_weight)
            return y.repeat(batch, 1) if batch > 1 else y
        layer.forward = MethodType(forward, layer)
        count += 1
    require(count > 0, 'Output graph has no active propagation layer')
    return count
