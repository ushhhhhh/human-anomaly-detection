# ShanghaiTech Campus

Place the extracted dataset in this folder.

## How to obtain it

```
Download shanghaitech.tar.gz from
  https://svip-lab.github.io/dataset/campus_dataset.html
and extract it inside the dataset root so that training/videos/ (or
training/frames/), testing/frames/ and testing/test_frame_mask/ exist.
```

## Annotation format

Frame-level 0/1 arrays in testing/test_frame_mask/<scene>_<clip>.npy; 13 camera scenes (prefix of the video id).

Check with: `python main.py check-datasets`
