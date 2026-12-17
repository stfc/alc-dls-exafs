# Third-Party Licenses and Attributions

## FEFF8.5L (`feff85exafs`) — BSD 2-Clause License

Portions of `md_exafs/phase_pad.py` (Packed ASCII Data decoding and `phase.pad`
layout) and `md_exafs/rehr_albers.py` (Rehr–Albers `genfmt` curved-wave
scattering-matrix evaluation, Wigner $d$-matrix recursion, spherical-wave
factors, and dipole/quadrupole coefficients) are Python/JAX ports of routines
from **FEFF8.5L** (`feff85exafs`, https://github.com/xraypy/feff85exafs),
originally distributed by the FEFF Project at the University of Washington under
the BSD 2-Clause License:

```text
Copyright (c) 1998-2015, The FEFF Project, University of Washington
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## JAX — Apache License 2.0

The optional `md-exafs[jax]` extra depends on [JAX](https://github.com/jax-ml/jax),
licensed under the Apache License, Version 2.0.
