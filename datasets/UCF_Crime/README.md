# UCF-Crime

Place the extracted dataset in this folder.

## How to obtain it

```
Request/download UCF-Crime from
  https://www.crcv.ucf.edu/projects/real-world/
Extract the videos (category folders, Training_Normal_Videos_Anomaly/,
Testing_Normal_Videos_Anomaly/) and the split/annotation text files
(Anomaly_Train.txt, Temporal_Anomaly_Annotation_for_Testing_Videos.txt)
anywhere inside the dataset root. The full set is ~100 GB; the config
uses max_videos and frame_stride to keep a laptop run manageable.
```

## Annotation format

TRAIN: video-level labels only (Anomaly_Train.txt) - cannot give frame metrics; only the normal training videos are used (one-class). TEST: temporal annotation file gives up to two anomalous frame intervals per video -> frame-level AUC and event metrics are valid on test.

Check with: `python main.py check-datasets`
