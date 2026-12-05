# Scientific methods

Every scientific algorithm in GeoForge is documented here with its mathematical
description, input requirements, assumptions, limitations and references, together
with the synthetic or analytical tests used to validate it.

No algorithms have been implemented yet (Phase 0). This page will grow as modules
pass their phase gates.

## Validation policy

- Algorithms are tested against known analytical or synthetic results.
- Boundary conditions, missing values and numerical stability are tested explicitly.
- Accuracy is never claimed beyond what the tests demonstrate.
- Input data are never silently modified.
