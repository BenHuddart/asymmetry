# Silicon photo-μSR captures

The **Grouping** and overlay captures open run 103277. The fit capture opens
runs 103277–103298 and runs two **Batch** series over the first microsecond:
the Green periods with a **Global** amplitude, then the Red periods with that
amplitude **Fixed**. Both use the file grouping, nominal detector balance and
good bins.

The other figures use the downloadable silicon lifetime script's plotting
functions. The script fits the weighted zero-offset calibration, and fits the
lifetime from the first six delay points.

Set `ASYMMETRY_CORPUS_ROOT` to the extracted corpus and run
`python -m docs.screenshots.capture_corpus --module silicon_photo` to replay
the captures.
