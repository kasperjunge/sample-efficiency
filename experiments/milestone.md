# A fixed-budget test for the first milestone

This is a proposed confirmatory protocol. The replay studies are exploratory. They use smaller models and different update sizes.

## Score the same task

Freeze the tokenizer, data manifest, 512-position context policy, held-out rows and content BPB computation. Evaluate all 525 retained validation rows at the last full update within 105,966,473 scored training bytes. Choose the update before inspecting scores. With the historical order and 16 rows per update, that is step 3251. No historical validation score exists there.

Count every scored presentation, including replay. Record row identities and distinct bytes separately. Include any extra training data used for selection or auxiliary losses in an explicit ledger. Do not select a favorable intermediate validation score and report it as the endpoint.

## Separate schedule from data selection

First compare a reproduction of the historical schedule with a schedule that fits the short budget. Hold architecture, initialization, batch order and optimizer fixed within seed. The historical learning rate was still 0.0003 at steps 3000 and 6500. A short run may benefit from a cooldown. Measure that before attributing improvements to data selection.

For a proposed schedule comparison, keep warmup and peak unchanged, then decay linearly from 0.0003 to 0.00003 over the final 650 updates in the short arm. Predict a lower endpoint BPB for the short arm. If the short arm wins, use it as an additional baseline for subsequent data interventions. If schedules trade places across seeds, report the individual scores.

## Count the work

With identical dense training graphs, compare total updates times batch targets, recording any extra forward passes or selection work separately. The historical run used 53,248,000 targets by step 6500. The proposed endpoint uses 26,632,192. Equal token counts alone are insufficient when the graph changes. Include forward and backward operations, optimizer work and selection cost in the compute ledger before accepting a new architecture. Report elapsed time and evaluation overhead separately.

At roughly 13,600 targets per second in the original log, the endpoint alone takes about 33 minutes of training per arm on that system. This estimate excludes setup and evaluation. Plan a separate budget for a paired comparison. Do not claim a replicated gain from one seed.

## Decide what the result means

Report the gap to 1.25 BPB and the paired difference from the concurrent control for every seed. An endpoint below 1.25 meets the exploratory score target if the resource caps hold. To estimate a twofold reduction, evaluate candidate and control on the same dense byte grid around their crossings and report bracket uncertainty. Preserve the test split until a candidate and protocol are frozen.

Source for throughput and learning rate is the historical train.log, SHA-256 `7624bfe0cf789a57298996f3ce9a1e663cac4da96e4e12d5a9d7563667951e70`. Steps 3000 and 6500 recorded 13,698 and 13,661 targets per second respectively. These are point estimates. Recheck throughput before a longer study.
