# Getting started

After [installing](installation.md) GeoMatrix with the well extra
(`pip install "geomatrix[well]"`):

```python
import geomatrix
from geomatrix.io.well import read_las

print(geomatrix.__version__)

well = read_las("example.las")  # LAS 1.2 / 2.0
print(well.summary())  # extent, sampling, per-curve statistics

gr = well.get_curve("GR")  # pandas Series indexed by depth
df = well.to_dataframe()  # whole well as a DataFrame
```

Next steps: the [well-log tutorial](tutorials/well-logs.md) and the
[scientific methods](scientific-methods.md) behind depth handling and resampling.
