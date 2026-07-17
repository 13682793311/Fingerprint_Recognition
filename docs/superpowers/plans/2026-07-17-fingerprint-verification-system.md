# Fingerprint Verification System Implementation Plan

> Branch: `feature/fingerprint-verification-system`
> Dataset: local `CrossMatch_Sample_DB` (never committed)

## Goal

Extend the current preprocessing demo into a local 1:1 fingerprint verification application. Users can enroll a person and finger from image files, verify a query image against the enrolled templates, manage local enrollment records, and evaluate the matcher on the CrossMatch sample dataset.

## Scope and constraints

- Keep Python 3.10, PyQt5, OpenCV, NumPy, scikit-image, and the standard-library SQLite module.
- Use the existing classical ridge thinning/minutiae approach; no deep-learning dependency.
- Identify a fingerprint by `(person_id, finger_id)`, not person alone.
- Support BMP, PNG, JPEG, and TIFF paths containing Chinese characters.
- Store minutiae templates and image metadata, not dataset image binaries.
- Preserve `save_img/` and do not copy the CrossMatch dataset into Git.
- Restore the corrupted Chinese UI and README text while retaining the existing preprocessing workflow.

## Task 1: Image loading and minutiae templates

Files:
- Modify: `pre_process.py`
- Create: `fingerprint/__init__.py`
- Create: `fingerprint/extractor.py`
- Create: `test_fingerprint_extractor.py`

Steps:
1. Write failing tests for Unicode TIFF loading, template JSON round trips, normalized coordinates, and removal of border/duplicate minutiae.
2. Run the extractor tests and confirm they fail because the new API does not exist.
3. Implement a small `Minutia`/`FingerprintTemplate` data model and JSON serialization.
4. Wrap preprocessing in `extract_template(path)` while preserving useful input resolution and returning preview images.
5. Filter minutiae near borders and merge nearby detections of the same type.
6. Run extractor tests and the existing UI tests.

## Task 2: Geometric minutiae matcher

Files:
- Create: `fingerprint/matcher.py`
- Create: `test_fingerprint_matcher.py`

Steps:
1. Write failing tests proving translated/rotated copies match, unrelated templates do not, minutiae are paired one-to-one, and empty templates score zero.
2. Confirm the tests fail because matcher behavior is absent.
3. Implement deterministic candidate alignment from same-type minutia pairs, angular/distance tolerances, and greedy one-to-one pairing.
4. Return a `MatchResult` with score, matched count, transform, and acceptance against a supplied threshold.
5. Run matcher and full regression tests.

## Task 3: SQLite enrollment database

Files:
- Create: `fingerprint/database.py`
- Create: `test_fingerprint_database.py`

Steps:
1. Write failing tests for schema creation, user enrollment, two templates per finger, duplicate handling, lookup, listing, and deletion.
2. Confirm failures before implementation.
3. Implement `users` and `fingerprint_templates` tables using only `sqlite3`, foreign keys, transactions, and JSON template payloads.
4. Keep the default database under local runtime data and ignore it in Git.
5. Run database and full regression tests.

## Task 4: CrossMatch dataset import and evaluation

Files:
- Create: `fingerprint/dataset.py`
- Create: `evaluate.py`
- Create: `test_fingerprint_dataset.py`

Steps:
1. Write failing tests for parsing `person_finger_scan.tif`, grouping by `(person_id, finger_id)`, and deterministic scan splits.
2. Implement dataset discovery without hard-coding the user's Downloads path.
3. Use scans 1-2 for enrollment, 3-5 for threshold calibration, and 6-8 for final testing.
4. Report genuine/impostor score distributions, recommended threshold, FAR, FRR, and EER-like crossing point.
5. Cache extracted templates outside the dataset folder to avoid repeated processing.
6. Run parser tests and a small smoke evaluation subset before the full dataset run.

## Task 5: PyQt5 verification UI

Files:
- Modify: `main.py`
- Modify: `test_main_ui.py`

Steps:
1. Write failing UI tests for three modes: feature analysis, enrollment, and verification.
2. Add person ID/name, finger ID, enrollment image selection, query selection, and verification result/score controls.
3. Connect UI actions to extractor, matcher, and database services without blocking tests with modal dialogs.
4. Add a compact data-management view for listing and deleting enrollments.
5. Restore readable Chinese labels and add TIFF to file filters.
6. Preserve the current three-image preprocessing display and existing testable helpers.
7. Run UI tests in offscreen mode and the full suite.

## Task 6: Runtime documentation and final verification

Files:
- Modify: `.gitignore`
- Modify: `README.md`
- Modify: `requirements.txt` only if a direct dependency is actually required

Steps:
1. Ignore local SQLite files, template cache, and runtime previews while preserving `save_img/`.
2. Document only installation, application start, enrollment/verification basics, and evaluation command.
3. Run `python -m unittest -v`.
4. Run a TIFF extraction smoke test against the local CrossMatch dataset.
5. Run a small enrollment/verification database smoke test in a temporary directory.
6. Review the diff for dataset files, secrets, generated databases, or unrelated changes before committing.

## Completion criteria

- A user can enroll a specific person's specific finger from two local image files.
- A user can select a query image and receive a score plus accept/reject result.
- Enrollment records persist in local SQLite and can be listed/deleted.
- CrossMatch TIFF files are supported and the split/evaluation command is reproducible.
- All automated tests pass and no dataset/runtime artifacts are tracked.
