---
id: G001
parent: null
---
# How can language models learn more from less experience?

## Ambition

Understand what determines sample efficiency well enough to predict which changes improve generalization, when and why. Use those predictions to design better learning systems.

## Progress

Pursue fundamental questions even when their immediate value for the milestone is unclear. Return to the milestone as explanations develop. Ask what each explanation predicts for the benchmark and where its predictions might stop holding.

Make predictions before testing them. Record where they hold, where they fail and how the explanation changes. Distinguish the effects of data, compute, architecture and learning algorithm.

## First milestone

Train from scratch on WikiText-103 to reach at most 1.25 validation bits per byte using at most 105,966,473 scored training bytes and no more compute than the historical reference. Count repeated presentations. Track unique experience separately.

The milestone is exploratory. We chose the threshold after seeing one run, and the first recorded success may lag the actual crossing. Define comparable compute and evaluation rules before training.

## Experimental autonomy and first budget

Choose the agenda, design and run experiments, train models and follow up on results independently. Record predictions and comparison rules before each test.

For the first session, use the local M4 for up to one elapsed hour from the start of research, including setup and analysis. Run one training job at a time. Use up to 2 GiB of additional storage, including public dataset downloads and checkpoints. No paid services.

Stop jobs within the budget and report findings, uncertainties and next steps. Ask before extending the budget or changing the goal.
