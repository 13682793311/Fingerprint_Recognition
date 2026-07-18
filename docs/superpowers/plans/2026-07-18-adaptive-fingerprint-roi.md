# Adaptive Fingerprint ROI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Automatically locate scanner-captured fingerprint texture and prevent background or ROI-edge pixels from entering skeleton, minutiae, and SIFT features.

**Architecture:** Add a small shared `fingerprint.roi` module that produces a boolean foreground mask from local contrast and gradient energy, keeps the largest connected fingerprint region, and derives an eroded safe-feature mask. Both the analysis UI pipeline and the enrollment/verification extractor consume these masks while preserving their public return types.

**Tech Stack:** Python 3.10, NumPy 2.2.6, OpenCV 4.10.0, scikit-image 0.25.2, unittest.

---

### Task 1: Shared adaptive ROI module

**Files:**
- Create: `fingerprint/roi.py`
- Create: `test_fingerprint_roi.py`

- [ ] **Step 1: Write failing ROI behavior tests**

Create a synthetic fingerprint helper and tests proving that the mask follows a shifted textured ellipse, rejects a flat image, cleans foreground outside the mask, and erodes a safe feature margin:

```python
import unittest

import cv2
import numpy as np

from fingerprint.roi import (
    clean_ridge_map,
    estimate_fingerprint_roi,
    safe_feature_mask,
)


def synthetic_fingerprint(center):
    image = np.full((160, 200), 255, dtype=np.uint8)
    yy, xx = np.indices(image.shape)
    ellipse = ((xx - center[0]) / 48.0) ** 2 + ((yy - center[1]) / 62.0) ** 2 <= 1.0
    ridges = 75 + 55 * np.sin((xx + 0.22 * yy) * np.pi / 5.0)
    image[ellipse] = np.clip(ridges[ellipse], 0, 255).astype(np.uint8)
    return image, ellipse


class FingerprintRoiTests(unittest.TestCase):
    def test_roi_follows_shifted_fingerprint_texture(self):
        image, expected = synthetic_fingerprint((142, 82))
        mask = estimate_fingerprint_roi(image)
        self.assertGreater(np.count_nonzero(mask & expected) / np.count_nonzero(expected), 0.80)
        self.assertLess(np.count_nonzero(mask & ~expected) / np.count_nonzero(~expected), 0.08)
        self.assertGreater(np.nonzero(mask)[1].mean(), 120)

    def test_flat_image_has_no_fingerprint_roi(self):
        mask = estimate_fingerprint_roi(np.full((160, 200), 255, dtype=np.uint8))
        self.assertFalse(mask.any())

    def test_clean_ridge_map_removes_pixels_outside_roi(self):
        roi = np.zeros((80, 80), dtype=bool)
        roi[15:65, 20:60] = True
        binary = np.zeros((80, 80), dtype=bool)
        binary[20:60, 30:50] = True
        binary[2:6, 2:6] = True
        cleaned = clean_ridge_map(binary, roi, min_size=20)
        self.assertTrue(cleaned[30, 40])
        self.assertFalse(cleaned[3, 3])
        self.assertFalse(cleaned[~roi].any())

    def test_safe_feature_mask_excludes_roi_boundary(self):
        roi = np.zeros((80, 80), dtype=bool)
        cv2.ellipse(roi.view(np.uint8), (40, 40), (25, 30), 0, 0, 360, 1, -1)
        safe = safe_feature_mask(roi, margin=6)
        self.assertTrue(safe[40, 40])
        self.assertFalse(safe[40, 16])
        self.assertLess(np.count_nonzero(safe), np.count_nonzero(roi))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the new tests and confirm the missing module failure**

Run: `conda run -n py310 python -m unittest test_fingerprint_roi -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'fingerprint.roi'`.

- [ ] **Step 3: Implement the minimal shared ROI functions**

Create `fingerprint/roi.py` with three focused functions. `estimate_fingerprint_roi` converts supported input shapes to grayscale, computes local standard deviation and Sobel energy, joins texture regions, fills the largest external contour, and refuses masks below two percent of the image:

```python
"""Adaptive foreground masks for scanner-captured fingerprint images."""

import cv2
import numpy as np
from skimage import morphology


def _grayscale_uint8(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image)
    if values.ndim == 3:
        values = cv2.cvtColor(values.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    if values.ndim != 2:
        raise ValueError("Fingerprint image must be a grayscale or BGR image")
    if values.dtype == np.uint8:
        return values
    return np.clip(values, 0, 255).astype(np.uint8)


def estimate_fingerprint_roi(
    image: np.ndarray,
    block_size: int = 16,
    min_local_std: float = 8.0,
    min_gradient_energy: float = 12.0,
    min_area_ratio: float = 0.02,
) -> np.ndarray:
    gray = _grayscale_uint8(image)
    window = max(5, int(block_size) | 1)
    values = gray.astype(np.float32)
    mean = cv2.boxFilter(values, cv2.CV_32F, (window, window))
    square_mean = cv2.boxFilter(values * values, cv2.CV_32F, (window, window))
    local_std = np.sqrt(np.maximum(square_mean - mean * mean, 0.0))
    gx = cv2.Sobel(values, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(values, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.boxFilter(cv2.magnitude(gx, gy), cv2.CV_32F, (window, window))
    texture = (local_std >= min_local_std) & (gradient >= min_gradient_energy)
    kernel_size = max(3, (window // 2) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    joined = cv2.morphologyEx(texture.astype(np.uint8), cv2.MORPH_CLOSE, kernel, iterations=2)
    joined = cv2.morphologyEx(joined, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(gray.shape, dtype=bool)
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < gray.size * min_area_ratio:
        return np.zeros(gray.shape, dtype=bool)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 1, thickness=cv2.FILLED)
    return mask.astype(bool)


def clean_ridge_map(binary: np.ndarray, roi: np.ndarray, min_size: int = 12) -> np.ndarray:
    ridge = np.asarray(binary, dtype=bool)
    mask = np.asarray(roi, dtype=bool)
    if ridge.shape != mask.shape:
        raise ValueError("Binary ridge map and ROI must have the same shape")
    return morphology.remove_small_objects(ridge & mask, min_size=min_size)


def safe_feature_mask(roi: np.ndarray, margin: int = 8) -> np.ndarray:
    mask = np.asarray(roi, dtype=np.uint8)
    if margin <= 0:
        return mask.astype(bool)
    size = 2 * int(margin) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.erode(mask, kernel).astype(bool)
```

- [ ] **Step 4: Run the ROI tests and tune only the declared defaults if the synthetic coverage assertions fail**

Run: `conda run -n py310 python -m unittest test_fingerprint_roi -v`

Expected: four tests PASS. Any tuning remains confined to `block_size`, `min_local_std`, and `min_gradient_energy`; do not add dataset-specific coordinates.

- [ ] **Step 5: Commit the shared ROI unit**

```powershell
git add fingerprint/roi.py test_fingerprint_roi.py
git commit -m "feat: add adaptive fingerprint roi"
```

### Task 2: Constrain the analysis UI skeleton and template detections

**Files:**
- Modify: `pre_process.py:54-152`
- Create: `test_pre_process.py`

- [ ] **Step 1: Write failing compatibility and mask tests**

Test that `process()` keeps its six-value API, produces no black skeleton outside the detected ROI, and that `feature_detect()` ignores otherwise valid template matches outside a supplied safe mask:

```python
import unittest

import numpy as np

from fingerprint.roi import estimate_fingerprint_roi, safe_feature_mask
from pre_process import feature_detect, process
from test_fingerprint_roi import synthetic_fingerprint


class PreProcessRoiTests(unittest.TestCase):
    def test_process_keeps_api_and_removes_skeleton_outside_roi(self):
        gray, _ = synthetic_fingerprint((132, 82))
        image = np.repeat(gray[:, :, None], 3, axis=2)
        outputs = process(image)
        self.assertEqual(len(outputs), 6)
        skeleton = outputs[2][:, :, 0] < 128
        processing_roi = safe_feature_mask(estimate_fingerprint_roi(gray), margin=4)
        processing_roi_2x = np.repeat(np.repeat(processing_roi, 2, axis=0), 2, axis=1)
        self.assertFalse(skeleton[~processing_roi_2x].any())

    def test_feature_detection_respects_valid_mask(self):
        skeleton = np.full((40, 40), 255.0)
        skeleton[20, 10:14] = 0.0
        valid = np.zeros((40, 40), dtype=bool)
        _, _, endings, branches = feature_detect(skeleton, valid_mask=valid)
        self.assertEqual(len(endings), 0)
        self.assertEqual(len(branches), 0)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the tests and verify the new argument/API assertions fail**

Run: `conda run -n py310 python -m unittest test_pre_process -v`

Expected: FAIL because `feature_detect()` has no `valid_mask` argument and skeleton pixels remain outside the ROI.

- [ ] **Step 3: Integrate ROI without changing `process()` outputs**

Import the shared helpers and change the function signature exactly to:

```python
from fingerprint.roi import clean_ridge_map, estimate_fingerprint_roi, safe_feature_mask


def feature_detect(img, valid_mask=None):
```

In both the endpoint and bifurcation template loops, replace the existing acceptance line:

```python
if tempalte_match == 0:
```

with this mask-aware condition:

```python
if tempalte_match == 0 and (
    valid_mask is None or bool(valid_mask[i, j])
):
```

Replace the complete existing `process` function with:

```python
def process(img):
    img = cv2.resize(img, (160, 160), interpolation=cv2.INTER_AREA)
    median_img = median(img)
    roi = estimate_fingerprint_roi(img)
    processing_roi = safe_feature_mask(roi, margin=4)
    dir_img = clean_ridge_map(
        direction_bw(median_img) > 0, processing_roi, min_size=10
    )
    skeleton_img_bw = morphology.skeletonize(dir_img)
    skeleton_img = np.where(skeleton_img_bw, 0, 255).astype(np.uint8)
    valid_mask = safe_feature_mask(roi, margin=8)
    raw, feature_img, end_data, cross_data = feature_detect(
        skeleton_img, valid_mask=valid_mask
    )
    return median_img, dir_img.astype(float), raw, feature_img, end_data, cross_data
```

- [ ] **Step 4: Run focused and UI regression tests**

Run: `conda run -n py310 python -m unittest test_pre_process test_main_ui -v`

Expected: all tests PASS and `process()` still supplies six values to `main.py`.

- [ ] **Step 5: Commit the analysis integration**

```powershell
git add pre_process.py test_pre_process.py
git commit -m "fix: constrain skeleton features to fingerprint roi"
```

### Task 3: Apply the same ROI to enrollment and verification templates

**Files:**
- Modify: `fingerprint/extractor.py:95-145`
- Modify: `test_fingerprint_extractor.py`

- [ ] **Step 1: Add failing extractor mask tests**

Extend `test_fingerprint_extractor.py` with tests for masked crossing-number extraction and blank-image degradation:

```python
from fingerprint.extractor import extract_template


def test_minutiae_extraction_respects_valid_mask(self):
    skeleton = np.zeros((40, 40), dtype=np.uint8)
    skeleton[10:30, 20] = 1
    valid = np.zeros((40, 40), dtype=bool)
    points = extract_minutiae_from_skeleton(skeleton, valid_mask=valid)
    self.assertEqual(points, ())


def test_blank_image_produces_empty_template(self):
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "blank.tif")
        cv2.imwrite(path, np.full((160, 200), 255, dtype=np.uint8))
        template = extract_template(path)
    self.assertEqual(template.minutiae, ())
    self.assertEqual(template.descriptor_count, 0)
```

- [ ] **Step 2: Run focused tests and confirm they fail**

Run: `conda run -n py310 python -m unittest test_fingerprint_extractor -v`

Expected: FAIL because `extract_minutiae_from_skeleton()` lacks `valid_mask` and blank input currently yields unmasked adaptive-threshold features.

- [ ] **Step 3: Mask minutiae and SIFT extraction**

Import the ROI helpers while keeping `FingerprintTemplate` JSON version and fields unchanged:

```python
from .roi import clean_ridge_map, estimate_fingerprint_roi, safe_feature_mask
```

Change the minutiae function signature and add the validation immediately after the existing `ridge` assignment:

```python
def extract_minutiae_from_skeleton(
    skeleton: np.ndarray, valid_mask: np.ndarray | None = None
) -> tuple[Minutia, ...]:
    ridge = (skeleton > 0).astype(np.uint8)
    valid = None if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if valid is not None and valid.shape != ridge.shape:
        raise ValueError("Skeleton and valid mask must have the same shape")
```

In the existing pixel loop, immediately after `if not ridge[y, x]: continue`, insert:

```python
    if valid is not None and not valid[y, x]:
        continue
```

In `extract_template`, keep the existing read, resize, CLAHE, and return metadata code. Replace the block from adaptive threshold creation through descriptor extraction with:

```python
    roi = estimate_fingerprint_roi(enhanced)
    binary = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 17, 4,
    )
    processing_margin = max(4, round(min(image.shape) * 0.01))
    processing_roi = safe_feature_mask(roi, margin=processing_margin)
    cleaned = clean_ridge_map(binary > 0, processing_roi, min_size=12)
    skeleton = morphology.skeletonize(cleaned)
    margin = max(4, round(min(image.shape) * 0.02))
    valid_mask = safe_feature_mask(roi, margin=margin)
    sift_mask = (roi.astype(np.uint8) * 255)
    _, descriptors = cv2.SIFT_create(
        nfeatures=500, contrastThreshold=0.02
    ).detectAndCompute(enhanced, sift_mask)
```

Finally replace the existing `minutiae=` argument in the returned template with:

```python
minutiae=extract_minutiae_from_skeleton(skeleton, valid_mask=valid_mask),
```

- [ ] **Step 4: Run extractor, service, matcher, and evaluation unit tests**

Run: `conda run -n py310 python -m unittest test_fingerprint_extractor test_fingerprint_service test_fingerprint_matcher test_fingerprint_evaluation -v`

Expected: all tests PASS; serialized templates and service interfaces remain compatible.

- [ ] **Step 5: Commit verification integration**

```powershell
git add fingerprint/extractor.py test_fingerprint_extractor.py
git commit -m "feat: apply fingerprint roi during template extraction"
```

### Task 4: Validate real CrossMatch samples and the complete project

**Files:**
- Modify only if calibration evidence requires it: `fingerprint/matcher.py:13`

- [ ] **Step 1: Run the complete automated test suite**

Run: `conda run -n py310 python -m unittest discover -v`

Expected: all discovered tests PASS.

- [ ] **Step 2: Run a real-data ROI sanity audit over all 408 TIFF files**

Run a read-only script that reports empty masks, masks occupying more than 90 percent of an image, and masks touching every image edge:

```powershell
conda run -n py310 python -c "from pathlib import Path; import numpy as np; from fingerprint.extractor import read_image; from fingerprint.roi import estimate_fingerprint_roi; fs=sorted(Path(r'C:\Users\aa136\Downloads\CrossMatch_Sample_DB').glob('*.tif')); ms=[estimate_fingerprint_roi(read_image(p,True)) for p in fs]; print({'files':len(fs),'empty':sum(not m.any() for m in ms),'over_90pct':sum(m.mean()>0.9 for m in ms),'all_edges':sum(m[0].any() and m[-1].any() and m[:,0].any() and m[:,-1].any() for m in ms)})"
```

Expected: `files` is 408, `empty` is 0, `over_90pct` is 0, and `all_edges` is 0. If the audit fails, adjust only shared ROI thresholds and rerun Tasks 1-3 tests before continuing.

- [ ] **Step 3: Rebuild cached templates and recalibrate**

Use a fresh cache so templates produced before ROI masking are not reused:

```powershell
conda run -n py310 python evaluate.py "C:\Users\aa136\Downloads\CrossMatch_Sample_DB" --cache-dir .fingerprint_cache_roi --json
```

Expected: exit code 0 with finite `threshold`, calibration FAR/FRR, and held-out FAR/FRR values. Compare the recommended threshold with `fingerprint.matcher.DEFAULT_THRESHOLD`; do not change the constant unless the new report demonstrates a different operating point at the configured maximum FAR.

- [ ] **Step 4: Visually verify the original UI failure case**

Run: `conda run -n py310 python main.py`

Open the same image used in the reported screenshot. Expected: no outer contour or right-side box skeleton, and red/green feature markers occur only inside the fingerprint texture region.

- [ ] **Step 5: Commit any evidence-driven threshold adjustment, or record a clean tree if none is needed**

If calibration requires a new constant, edit only `DEFAULT_THRESHOLD`, rerun `test_fingerprint_matcher`, and commit:

```powershell
git add fingerprint/matcher.py
git commit -m "calibrate matcher after roi segmentation"
```

If no threshold change is needed, make no empty commit. Finish with `git status --short` and expect no output.
