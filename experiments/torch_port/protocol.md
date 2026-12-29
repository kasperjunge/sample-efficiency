# PyTorch migration checks

Before executing the port, freeze these checks against the existing E005, E011, E019, E020 and E021 records. Use the original shuffled, isolated validation rows, no test examples. No fitting on validation. For saved weights require each overall BPB within 0.001 of its recorded value (one third of the 0.003 practical difference). Check every suffix length, hit and target vote against the cached independent E019 computation. Check the constant versus cooldown sign and the joint versus fixed sign on both seeds. Report absolute errors. This measures scoring portability only.

For fresh training, compare initial losses, gradients, throughput and endpoint BPB separately. Use the same 3,251 updates, seed-matched baseline and joint model and identical ordered bytes. Predict joint beats fixed by >0.003 on each seed. Report deviations from original endpoints and call close agreement only within 0.003. Different random generators or kernel rounding can change trajectories. Keep a record of what actually ran. No test access, parameter tuning or new research interventions.

## Small-model replication

Before running the PyTorch replay comparison, reuse E002 seeds 101–106, its sampling and the shared prefix. Use PyTorch initialization with the same initialization distributions. Predict that both continuations improve mean validation BPB, that fresh wins on average by more than mean absolute replica variation, and that replay wins on the familiar subset. Report mixed signs without tuning. Also compare mean retained fraction against the historical 96.4%, with 90% or more indicating most of the fresh gain retained. This is independent of the full-size decoder check.
