# Animation trim example

Run the example from the repository root:

```bash
python examples/trim_animation.py
```

It writes three files to `examples/trim_animation_output/`:

- `source.apng`: a transparent, partially updating animation with irregular
  frame delays.
- `clip.apng`: the requested `[0.23s, 0.87s]` segment.
- `comparison.html`: the original and the clip side by side over a checkerboard
  background so that transparency and playback timing are easy to compare.

The script also checks that every exported frame matches the corresponding
composited source frame and that the exported durations add up to the requested
time span.
