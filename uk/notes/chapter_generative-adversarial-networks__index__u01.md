# Notes on chapter_generative-adversarial-networks/index.md#u01 (codex gpt-6.2-sol (medium), 2026-11-29 07:27 UTC)

- 65e2309c: The RGB count refers to channel values. The grayscale count refers to one value per pixel.
- f8aad7b5: The formula shown after “non-saturating weights” is the effective divergence of the non-saturating generator loss. See “Effective Divergence of the Non-Saturating Loss” in gan.md.
- d36a1bfa: The English lead-in counts three scenarios, but the slide has two numbered questions. The second presents three failure cases, so the lead-in gives no count.
- 11e01bae: The non-saturating gradient weight approaches one for very negative logits. Smoothing or penalizing the critic is a separate way to address weak gradients and does not by itself imply a unit weight.
