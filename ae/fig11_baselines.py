"""Fig. 11 Clustering and K-means reordering baselines."""
import torch


def bootes_spectral_wave_reorder(
    mask_float,
    wave_size=132,
    spectral_dim=3,
    waves_per_cluster=4,
    n_iter=20,
    kmeans_iter=8,
    cluster_count=None,
    apply_nnz_refinement=True,
):
    """Bootes-style spectral clustering adapted to FA4 wave scheduling.

    Bootes clusters rows in a normalized-Laplacian spectral embedding.  A raw
    cluster label is not enough for this kernel: FA4 wants a concrete row order
    with wave-sized groups and descending-NNZ execution inside each wave.  This
    variant therefore does:

      1. build implicit W = M @ M.T row-overlap graph,
      2. compute the first ``spectral_dim`` non-trivial eigenvectors of
         D^-1/2 W D^-1/2 by deflated power iteration,
      3. run small per-head KMeans in that embedding,
      4. emit cluster-local rows in NNZ-descending order,
      5. apply the same wave mean-NNZ and intra-wave NNZ-desc scheduling.
    """
    H, MB, NB = mask_float.shape
    device = mask_float.device
    spectral_dim = max(1, int(spectral_dim))
    waves_per_cluster = max(1, int(waves_per_cluster))
    if cluster_count is None:
        n_clusters = max(
            1,
            (MB + wave_size * waves_per_cluster - 1)
            // (wave_size * waves_per_cluster),
        )
    else:
        n_clusters = max(1, min(MB, int(cluster_count)))
    n_waves = (MB + wave_size - 1) // wave_size

    M = mask_float.float()
    Mt = M.transpose(1, 2)
    nnz = M.sum(dim=2)

    ones = torch.ones(H, MB, 1, device=device)
    deg = torch.bmm(M, torch.bmm(Mt, ones)).squeeze(2)
    dinv = deg.clamp(min=1e-8).rsqrt()
    trivial = deg.clamp(min=0.0).sqrt()
    trivial = trivial / trivial.norm(dim=1, keepdim=True).clamp(min=1e-8)

    def norm_adj_mv(v):
        x = dinv * v
        y = torch.bmm(M, torch.bmm(Mt, x.unsqueeze(2))).squeeze(2)
        return dinv * y

    def project_out(v, basis):
        for b in basis:
            v = v - (v * b).sum(dim=1, keepdim=True) * b
        return v

    gen = torch.Generator(device=device).manual_seed(42)
    basis = [trivial]
    eigvecs = []
    for _ in range(spectral_dim):
        v = torch.randn(H, MB, device=device, generator=gen)
        v = project_out(v, basis)
        v = v / v.norm(dim=1, keepdim=True).clamp(min=1e-8)
        for _ in range(n_iter):
            v = norm_adj_mv(v)
            v = project_out(v, basis)
            v = v / v.norm(dim=1, keepdim=True).clamp(min=1e-8)
        eigvecs.append(v)
        basis.append(v)

    emb = torch.stack(eigvecs, dim=2)  # (H, MB, spectral_dim)
    emb = emb / emb.norm(dim=2, keepdim=True).clamp(min=1e-8)
    result = torch.empty(H, MB, dtype=torch.long, device=device)

    for h in range(H):
        E = emb[h]
        nnz_h = nnz[h]
        # Deterministic quantile initialization along the strongest non-trivial
        # spectral axis.  It is cheap and avoids CPU sklearn dependency.
        order0 = E[:, 0].argsort()
        if n_clusters == 1:
            centers = E[order0[:1]].clone()
        else:
            pos = torch.linspace(0, MB - 1, n_clusters, device=device).round().long()
            centers = E[order0[pos]].clone()

        assign = torch.zeros(MB, dtype=torch.long, device=device)
        for _ in range(kmeans_iter):
            dist = (E[:, None, :] - centers[None, :, :]).square().sum(dim=2)
            assign = dist.argmin(dim=1)
            new_centers = torch.zeros_like(centers)
            counts = torch.zeros(n_clusters, device=device, dtype=E.dtype)
            # Deterministic reduction instead of floating-point atomic index_add.
            membership = torch.nn.functional.one_hot(assign, num_classes=n_clusters).to(E.dtype)
            new_centers = membership.transpose(0, 1) @ E
            counts = membership.sum(dim=0)
            nonempty = counts > 0
            centers = torch.where(
                nonempty.unsqueeze(1),
                new_centers / counts.clamp(min=1).unsqueeze(1),
                centers,
            )
            centers = centers / centers.norm(dim=1, keepdim=True).clamp(min=1e-8)

        if apply_nnz_refinement:
            cluster_mean_nnz = torch.full((n_clusters,), -1.0, device=device)
            for c in range(n_clusters):
                rows = torch.nonzero(assign == c, as_tuple=False).flatten()
                if rows.numel() > 0:
                    cluster_mean_nnz[c] = nnz_h[rows].float().mean()
            cluster_order = cluster_mean_nnz.argsort(descending=True)
        else:
            # KMeans centers are initialized in spectral-axis order, so label
            # order is the deterministic clustering order. Preserve original
            # row order inside each label and avoid all NNZ-based refinement.
            cluster_order = torch.arange(n_clusters, device=device)

        chunks = []
        for c in cluster_order:
            rows = torch.nonzero(assign == c, as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            if apply_nnz_refinement:
                rows = rows[nnz_h[rows].argsort(descending=True)]
            chunks.append(rows)
        result[h] = torch.cat(chunks, dim=0)[:MB]

    if not apply_nnz_refinement:
        return result.contiguous()

    pad = n_waves * wave_size - MB
    if pad > 0:
        pad_idx = torch.arange(MB, MB + pad, device=device).unsqueeze(0).expand(H, -1)
        order_pad = torch.cat([result, pad_idx], dim=1)
        nnz_full = torch.cat([nnz, torch.zeros(H, pad, dtype=nnz.dtype, device=device)], dim=1)
    else:
        order_pad = result
        nnz_full = nnz

    wave_rows = order_pad.view(H, n_waves, wave_size)
    wave_nnz = torch.gather(nnz_full, 1, order_pad).view(H, n_waves, wave_size)
    within_wave_order = wave_nnz.argsort(dim=2, descending=True)
    wave_rows = torch.gather(wave_rows, 2, within_wave_order)
    wave_nnz = torch.gather(wave_nnz, 2, within_wave_order)

    wave_order = wave_nnz.float().mean(dim=2).argsort(dim=1, descending=True)
    result_padded = torch.gather(wave_rows, 1, wave_order.unsqueeze(2).expand_as(wave_rows))
    valid_mask = result_padded < MB
    return result_padded[valid_mask].view(H, MB).contiguous()


def distances(x,centers,row_norm):
    return (row_norm[:,:,None]+centers.square().sum(2)[:,None,:]
            -2*torch.bmm(x,centers.transpose(1,2))).clamp_min_(0)


def vanilla_kmeans(mask, clusters=16, max_iter=20, seed=42):
    assert mask.ndim == 3 and mask.dtype == torch.bool
    x = mask.float(); heads, rows, _ = x.shape; clusters = min(clusters, rows)
    generator = torch.Generator(device=mask.device).manual_seed(seed)
    initial = torch.stack([torch.randperm(rows, generator=generator, device=mask.device)[:clusters]
                           for _ in range(heads)])
    centers = x.gather(1, initial[:,:,None].expand(heads, clusters, x.shape[2]))
    row_norm = mask.sum(2).float()
    previous = None; converged = False
    for iteration in range(max_iter):
        labels = distances(x, centers, row_norm).argmin(2)
        if previous is not None and torch.equal(labels, previous):
            converged = True; break
        membership = torch.nn.functional.one_hot(labels, num_classes=clusters).float()
        counts = membership.sum(1)
        sums = torch.bmm(membership.transpose(1,2), x)
        centers = torch.where(counts[:,:,None]>0, sums/counts.clamp_min(1)[:,:,None], centers)
        previous = labels
    labels = distances(x, centers, row_norm).argmin(2)
    sizes = torch.nn.functional.one_hot(labels, num_classes=clusters).sum(1)
    objective = distances(x, centers, row_norm).gather(2, labels[:,:,None]).sum((1,2))
    order = labels.argsort(dim=1, stable=True)
    return order, dict(initial_rows=initial, labels=labels, centers=centers, cluster_sizes=sizes,
                      objective=objective, iterations=iteration+1, converged=converged)

def construct(mask, mode):
    if mode == "clustering":
        return bootes_spectral_wave_reorder(mask.float(), spectral_dim=1, n_iter=20,
                                            kmeans_iter=8, cluster_count=16, apply_nnz_refinement=False)
    if mode == "kmeans":
        order, _ = vanilla_kmeans(mask, clusters=16, max_iter=20, seed=42)
        return order
    raise ValueError(mode)
