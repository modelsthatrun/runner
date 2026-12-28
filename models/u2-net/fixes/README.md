# U²-Net: runs with a fix

The README pins Python 3.6, numpy 1.15.2 and scikit-image 0.14.0. None of them installs on a Python that this tool
supports, so `pyproject.toml` pins current versions. The repository's code runs on them unchanged, with one difference
in its input.

`RescaleT` in `data_loader.py` shrinks the photo with `skimage.transform.resize(image, (320, 320), mode='constant')`
and leaves `anti_aliasing` at its default:

- **scikit-image 0.14.0**, the README's version: no anti-aliasing (`skimage/transform/_warps.py`, `anti_aliasing = False`).
- **Later versions**: a Gaussian blur before the resize, whenever the image gets smaller.

So on a current version the network sees a blurred photo, and a call spends most of its time on that blur. On the timing
photo, in a quick try that is not a measurement (2026-12-28), `u2net` took about 148 ms a call with the blur and 57 ms
without it, and the two masks
differed by 0.007 on average on a 0–1 scale.

The fix passes `anti_aliasing=False`, which is what the authors' version did. `adapter.py` sets it when it loads the
model. No file of the repository is changed.
