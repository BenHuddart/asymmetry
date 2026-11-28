# Silicon photo-μSR captures

The **Grouping** and **Single** captures open run 103277. The **Single**
capture switches between Green and Red using **RG Mode**, then fixes the Red
amplitude at the fitted Green amplitude. Both fits use the file grouping,
nominal detector balance, and good bins from the first microsecond.

The other figures use the downloadable silicon lifetime script's plotting
functions. The script overlays the two period reductions, fits the weighted
zero-offset calibration, and fits the lifetime from the first six delay points.

Set `ASYMMETRY_CORPUS_ROOT` to the extracted corpus and run
`python -m docs.screenshots.capture_corpus --module silicon_photo` to replay
the captures.
