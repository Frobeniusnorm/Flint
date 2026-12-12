Reference for comparing Flint's NAFNet with PyTorch on the same GPU.

- `torch_nafnet.py`: NAFNet in idiomatic PyTorch (structure of the official
  implementation, same presets and parameter counts as `nafnet`), times forward
  passes or training steps: `python3 torch_nafnet.py --preset tiny --size 256`
  or `--train --size 128 --batch-size 4`.
- `memwatch.py`: runs a command and reports wall time, peak host RSS and peak
  GPU VRAM/GTT usage (sampled from sysfs, relative to before the start), e.g.
  `python3 memwatch.py ../nafnet bench --preset tiny --size 256` and
  `python3 memwatch.py python3 torch_nafnet.py --preset tiny --size 256`.
