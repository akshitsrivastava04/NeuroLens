import torch 
from interp_harness.utils.kmeans import kmeans 

def test_kmeans_seperates_blobs_and_is_deterministic():
    torch.manual_seed(0)
    torch.manual_seed(0)
    a = torch.randn(50, 4) + 10
    b = torch.randn(50, 4) - 10
    x = torch.cat([a, b])
    c1, l1 = kmeans(x, 2, seed=3)
    c2, l2 = kmeans(x, 2, seed=3)
    assert torch.equal(l1, l2)                       
    assert len(set(l1[:50].tolist())) == 1           
    assert len(set(l1[50:].tolist())) == 1
    assert l1[0] != l1[50]