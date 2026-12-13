# Third-party notices

This source release contains integration code for external research projects but
does not vendor their full repositories or model checkpoints.

## Audio Adversarial Examples

The adapter under
`experiments/attacks/audio_adversarial_examples/` targets Nicholas
Carlini's `audio_adversarial_examples` project:

- Upstream: <https://github.com/carlini/audio_adversarial_examples>
- The upstream license text is preserved in that adapter directory.
- DeepSpeech sources and checkpoints are not included. Obtain compatible copies
  from their official upstream sources and review their licenses separately.

## Prepend Acoustic Attack

The adapter under
`experiments/attacks/prepend_acoustic_attack/` was developed
against:

- Upstream: <https://github.com/rainavyas/prepend_acoustic_attack>
- Upstream source files are not vendored here. Review the upstream repository's
  current terms before installing or redistributing it.

## DFL defense

The DFL defense directory retains `OFFICIAL_LICENSE.txt`. Any official model
weights must be downloaded separately and remain subject to their original
terms.

Model repositories, datasets, and APIs used by the experiment scripts may have
additional terms. Their inclusion in command examples does not grant a license
to those assets or services.
