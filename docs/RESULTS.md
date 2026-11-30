# Results

## Setup

- **Diarizer:** NVIDIA Nemotron 3 Diarization (8 output slots), Core ML.
- **Embeddings:** pyannote community-1 WeSpeaker ResNet34, Core ML.
- **Settings:** the package defaults (`SlotRecluster.Settings()`).
- **Metric:** DER from pyannote.metrics, collar 0.25 s, overlapped speech skipped.
- **References:**
  - 5 public meetings with official named-turn transcripts aligned to the recognized words: 3 Russian, and
    2 UK Parliament committees;
  - the 16 AMI test meetings with their manual annotation;
  - 6 Russian recordings with manual speaker labels.

"Before" is the diarizer's own answer, one speaker per slot. "After" is the same audio through SlotRecluster.

## Recordings that change

| recording | real speakers | clusters | DER |
|---|---:|---|---|
| Russian public meeting, 59 min | 12 | 8 → 12 | 14.06 → 3.04 |
| Russian public meeting, 65 min | 14 | 8 → 14 | 25.51 → 10.00 |
| UK Parliament committee, 48 min | 9 | 8 → 9 | 4.73 → 3.65 |
| UK Parliament committee, 60 min | 10 | 8 → 10 | 12.89 → 3.64 |
| Russian podcast | 3 | 4 → 3 | 17.13 → 11.56 |
| Russian two-speaker recording | 2 | 3 → 2 | 12.09 → 10.90 |

The first four have more people than the diarizer has slots. The last two are false splits: the diarizer gave
one person two slots, and the cross-slot merge joins them.

## Recordings that do not change

The other 21 labelled recordings come out with DER, speaker confusion and JER identical to the digit:

- all 16 AMI test meetings;
- a 66-minute Russian public meeting with 6 speakers;
- 4 of the 6 Russian recordings with manual labels.

Their diarizer output is not saturated and holds no false split, so SlotRecluster leaves them as they are.
