# CUHK Avenue

Place the extracted dataset in this folder.

## How to obtain it

```
Download 'Avenue Dataset.zip' and 'ground_truth_demo.zip' from
  http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html
and extract both inside the dataset root so that training_videos/,
testing_videos/ and testing_label_mask/ exist somewhere inside it.
(Alternatively put frame-level labels in <root>/frame_labels/<id>.npy.)
```

## Annotation format

Pixel masks per frame in testing_label_mask/<n>_label.mat (volLabel); a frame is anomalous if its mask is non-empty.

Check with: `python main.py check-datasets`
