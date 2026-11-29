# Notes on chapter_convolutional-modern/batch-norm.md#u03 (codex gpt-6.2-sol (medium), 2026-11-29 05:23 UTC)

- a2b632d1, 66985a96: The example reports the largest absolute slice mean and the average variance over the slices. The additive epsilon makes each variance slightly less than one before rounding.
- 06591bb6, bd9a94bf: The answer counts 128 scalar entries across two buffers of 64 values each.
- d137458d: The batch-size threshold is training guidance, as shown in the accompanying decision tree. Evaluation can fold the fixed transform into the convolution irrespective of batch size.
