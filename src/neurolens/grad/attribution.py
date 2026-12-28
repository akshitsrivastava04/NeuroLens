"""Attribution Patching (AtP): first oirder estimate of activation patching."""


def logit_diff(good_id, bad_id, position=-1):
    """Metric: logit of the right answer minus the wrong one, at one position"""

    def metric(logits):
        return logits[0, position, good_id] - logits[0, position, bad_id]
    return metric 

def attribution_patching(h, clean, corrupt, sites, metric):
    """Estimate the effect of patching each site and position from clean into corrupt"""

    _, clean_acts = h.run(clean, taps=sites)
    _, corrupt_acts, grads = h.run_with_grad(corrupt, sites, metric)

    scores = {}
    for s in sites: 
        delta = clean_acts[s] - corrupt_acts[s]
        effect = (delta.float() * grads[s].float()).sum(-1)
        scores[s] = effect[0]
    return scores 
