import torch 

def kmeans(x, k, iters=50, seed=0):
    """Lloyd's k means with k-means++ init. x: (N, d), N >= k.
    Returns (centroids (k,d), label(N,)). Deterministic for a given seed.
    """

    g = torch.Generator().manual_seed(seed)
    n = x.shape[0]

    idx = [int(torch.randint(n, (1,), generator=g))]
    for _i in range(1, k):
        d2 = torch.cdist(x, x[idx]).min(1).values ** 2
        idx.append(int(torch.multinomial((d2 / d2.sum()).cpu(), 1, generator=g)))
    c = x[idx].clone()

    for _ in range(iters):
        labels = torch.cdist(x, c).argmin(1)
        new = torch.stack([
            x[labels == j].mean(0) if (labels == j).any() else c[j]   # keep empty centres
            for j in range(k)
        ])
        if torch.allclose(new, c):
            break 
        c = new 
    return c, torch.cdist(x, c).argmin(1)
