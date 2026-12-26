# Acknowledgements

NeuroLens is an independent implementation. It builds on these methods and projects;
no code was copied from them unless stated.

## Methods
- **Logit lens**: nostalgebraist, "interpreting GPT: the logit lens", LessWrong, 2020.
- **Tuned lens**: Belrose et al., "Eliciting Latent Predictions from Transformers with the
  Tuned Lens", 2023. arXiv:2303.08112
- **J-lens (Jacobian lens)**: Gurnee et al., 2026. https://transformer-circuits.pub/2026/workspace
- **J++ lens and R-lens (LRP rules)**: Circuits Updates, October 2026
  (https://transformer-circuits.pub/2026/october-update/), with the reference harness
  https://github.com/safety-research/jpp_lens (Apache-2.0). Our objective, search,
  routing and evaluation protocol follow that harness; the code is our own.
- **Causal tracing**: Meng et al., "Locating and Editing Factual Associations in GPT"
  (ROME), 2022. arXiv:2202.05262
- **Attribution patching**: Neel Nanda, "Attribution Patching: Activation Patching at
  Industrial Scale", 2023.
- **Edge attribution patching**: Syed, Rager & Conmy, "Attribution Patching Outperforms
  Automated Circuit Discovery", 2023. arXiv:2310.10348
- **AtP\* (QK fix, GradDrop)**: Kramár, Lieberum, Shah & Nanda, "AtP\*: An efficient and
  scalable method for localizing LLM behaviour to components", 2024. arXiv:2403.00745
- **MLP neurons (max-activating examples, neuron contributions to logits)**: Geva et al.,
  "Transformer Feed-Forward Layers Are Key-Value Memories", 2021. arXiv:2012.14913
- **Integrated gradients**: Sundararajan, Taly & Yan, "Axiomatic Attribution for Deep
  Networks", 2017. arXiv:1703.01365
- **Patchscopes**: Ghandeharioun et al., "Patchscopes: A Unifying Framework for Inspecting Hidden
  Representations of Language Models", 2024. arXiv:2401.06102
- **Probe control tasks and selectivity**: Hewitt & Liang, "Designing and Interpreting Probes with
  Control Tasks", 2019. arXiv:1909.03368
- **Steering side effects (KL on benign text)**: after Stickland et al., "Steering Without Side Effects:
  Improving Post-Deployment Control of Language Models", 2024. arXiv:2406.15518
- **Transcoders**: Dunefsky et al., "Transcoders Find Interpretable LLM Feature Circuits", 2024.
  arXiv:2406.11944. Pretrained weights: Gemma Scope 2 (Google DeepMind, CC-BY-4.0). File formats follow
  SAELens and circuit-tracer
- **Directional ablation**: Arditi et al., "Refusal in Language Models Is Mediated by a
  Single Direction", 2024. arXiv:2406.11717
- **Direct logit attribution and per-head decomposition**: Elhage et al., "A Mathematical
  Framework for Transformer Circuits", 2021.
  https://transformer-circuits.pub/2021/framework/index.html
- **Head-level activation patching**: Wang et al., "Interpretability in the Wild: a Circuit
  for Indirect Object Identification in GPT-2 small", 2022. arXiv:2211.00593

## Software
- **vLLM-Hook** (IBM, https://github.com/IBM/vLLM-Hook): the export targets its public
  config formats (v1.0.2: steering, attention and hidden-state capture). NeuroLens does not depend on it.
- **PyTorch** (`torch.export`, FX, `torch.compile`) and **Hugging Face Transformers**.
- **nnsight**: used during development as an independent reference; not a runtime dependency.

## Evaluation data
The J-lens readout evaluations (association, multihop, multilingual, order-ops, poetry, typo)
come from the jpp_lens repository and are not redistributed here.