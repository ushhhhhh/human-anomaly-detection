# Dataset verification: ucsd_ped2

- Result: **PASS**
- Location: `UCSDped2/` under the dataset root
- Train: 16 clips, 2550 frames (all normal)
- Test: 12 clips, 2010 frames, 1648 anomalous per `UCSDped2.m`
- Frame size / type: {'(240, 360)': 28} / {'uint8': 28}
- Byte-identical frames shared by train and test: 0
- Loader: 16 train / 12 test videos; train labels [0] (0 = normal)

## Test clips

| clip | frames | GT ranges (0-based) | anomalous | mask agreement |
|---|---|---|---|---|
| Test001 | 180 | [[60, 179]] | 120 | 1.0 |
| Test002 | 180 | [[94, 179]] | 86 | 1.0 |
| Test003 | 150 | [[0, 145]] | 146 | 1.0 |
| Test004 | 180 | [[30, 179]] | 150 | 1.0 |
| Test005 | 150 | [[0, 128]] | 129 | 1.0 |
| Test006 | 180 | [[0, 158]] | 159 | 1.0 |
| Test007 | 180 | [[45, 179]] | 135 | 1.0 |
| Test008 | 180 | [[0, 179]] | 180 | 1.0 |
| Test009 | 120 | [[0, 119]] | 120 | 1.0 |
| Test010 | 150 | [[0, 149]] | 150 | 1.0 |
| Test011 | 180 | [[0, 179]] | 180 | 1.0 |
| Test012 | 180 | [[87, 179]] | 93 | 1.0 |

## Training clips

| clip | frames |
|---|---|
| Train001 | 120 |
| Train002 | 150 |
| Train003 | 150 |
| Train004 | 180 |
| Train005 | 180 |
| Train006 | 150 |
| Train007 | 150 |
| Train008 | 120 |
| Train009 | 180 |
| Train010 | 180 |
| Train011 | 180 |
| Train012 | 180 |
| Train013 | 180 |
| Train014 | 150 |
| Train015 | 150 |
| Train016 | 150 |

## Problems

- none

## Notes

- Train015: non-frame files ignored by the loader: ['.DS_Store']
- Test001: non-frame files ignored by the loader: ['.DS_Store']
- Test002: non-frame files ignored by the loader: ['.DS_Store']
- Test003: non-frame files ignored by the loader: ['.DS_Store']
- Test004: non-frame files ignored by the loader: ['.DS_Store']
- Test005: non-frame files ignored by the loader: ['.DS_Store']
- Test007: non-frame files ignored by the loader: ['.DS_Store']
- Test008: non-frame files ignored by the loader: ['.DS_Store']
- Test009: non-frame files ignored by the loader: ['.DS_Store']
- Test011: non-frame files ignored by the loader: ['.DS_Store']
