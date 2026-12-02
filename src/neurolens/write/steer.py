from interp_harness.write.ablate import mean_activation

def diff_of_means(h, positive, negative, site, position=-1):
    """Steering vector: mean activation on `positive` prompts minus on `negative`."""
    return mean_activation(h, positive, site, position) - mean_activation(h, negative, site, position)

def steer(h, prompt, site, vector, alpha=1.0, positions=None):
    logits, _ = h.run(prompt, adds={site: (alpha * vector, positions)})
    return logits