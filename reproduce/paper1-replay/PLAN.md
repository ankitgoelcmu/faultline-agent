# Post hoc software diagnostic on the issue 608 reconstruction

Frozen 2026-12-24T22:04:48Z before execution. This is neither preregistered nor a model study.
Starting ZIP SHA-256 6a53cedc0ebe45b43e34f92bcca9059f44ee1b8705a7b7f0245fe66ebd6644f4.
Benchmark 768f3d8fe8528b4f32a5096f9ed008ae50f48ead with the RC1 integration, tau2-faults 0.1.0
and ce715c35cfaaf1efb8f05056f498129e3cced0c6 tests. Keep RC1 grid, reference actions,
two retries and fault settings. Use the first task in each domain at seed 1 for smoke.

Generate once per identity within each run. Grade copies against fresh environments.
Compare A replay, B live with plug-in, C live with ordinary strict and fallback, D ordinary
lenient replay alone, S ordinary strict alone for all 600 including clean controls.
Capture direct gold and replay pairs, recompute DB equality and compare totals separately.
Report both transition directions and ties. Test the prediction of four losses and no gains
among 584 live passes, with five state differences. Hold unexplained A/B/C or fallback
discrepancies. Never assign grades to strict exceptions.

Frozen source SHA-256


    e144cbfa15378ea50c816cba42c39d83f842d1e7c2f982816f1d63a45443c05a  compare.py
    ec13c04b9ee4dc0764a9f222a9417c2ef94d9ef9e9c3452aba712876d71003a4  data/tasks.json
    fd05c530abe72300a504c9c61bf19208d08db69ba72a3f53fb52244ff99e4db2  requirements.lock
    7fe1f09923cbab73ffea0133d93b92ffeb890ca109df46e0b2d3647a4832499a  patches/tau2-bench.patch
