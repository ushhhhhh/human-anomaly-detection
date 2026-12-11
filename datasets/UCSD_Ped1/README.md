# UCSD Ped1

Place the extracted dataset in this folder.

## How to obtain it

```
Download UCSD_Anomaly_Dataset.tar.gz from
  http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm
and extract it so that the folder 'UCSDped1' (containing Train/ and Test/)
is somewhere inside the dataset root.
```

## Annotation format

Frame-level: UCSDpedX.m lists 1-based anomalous frame ranges per test clip (pixel masks TestXXX_gt/ used as fallback).

Check with: `python main.py check-datasets`
