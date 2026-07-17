# Fingerprint Verification UI Design

## Objective

Extend the existing PyQt5 fingerprint feature-analysis window into a local fingerprint verification application without replacing its established visual identity. The original header, warm card layout, three image previews, feature result cards, and local-processing message remain recognizable.

## Navigation and visual structure

A compact row of four mode buttons sits below the existing header:

1. Feature Analysis
2. Fingerprint Enrollment
3. Identity Verification
4. Record Management

Only the content area changes when a mode is selected. The header, brand mark, status badge, primary action styling, spacing, card shapes, and existing cream/brown palette remain consistent across modes. This avoids a sidebar, wizard, or visually separate administration interface.

## Feature Analysis mode

This mode preserves the current workflow and public widget attributes used by tests:

- original, skeleton, and feature image cards;
- ending and bifurcation result cards;
- Unicode-safe image reading and writing;
- BMP, PNG, JPEG, and TIFF file selection;
- readable Chinese labels instead of the currently corrupted text.

## Fingerprint Enrollment mode

The user enters a person ID, display name, and finger ID, then selects exactly two images of the same finger. The application extracts two templates and stores them in the local SQLite database. Re-enrolling the same source image updates its template instead of creating a duplicate.

The save action is disabled while extraction is running. Success leaves a visible status message and refreshes record management. Missing fields, unreadable images, or extraction failures show concise Chinese error messages without discarding valid existing records.

## Identity Verification mode

The user enters the claimed person ID and finger ID, then selects one query image. The application extracts one query template and compares it with every stored template for that claimed finger. The highest score is displayed with:

- accepted or rejected result;
- numeric score;
- calibrated threshold (`0.026`);
- matched template count/context.

If no enrollment exists for that identity and finger, verification stops with a clear message.

## Record Management mode

A compact table lists person ID, name, finger ID, and template count. The user may refresh the table or delete one selected finger enrollment after confirmation. Deletion removes the person's user row only when no other finger templates remain.

## Application architecture

A small `FingerprintService` coordinates extraction, matching, and `FingerprintDatabase`. The UI calls this service and does not contain SQL or score-selection logic. The service is created lazily so opening the application or running UI tests does not create a database file.

Runtime data uses `data/fingerprints.db`. The `data/` database and temporary previews are ignored by Git; `save_img/` remains tracked and untouched.

## Data flow

Enrollment:

`two image paths -> extract two templates -> SQLite transaction -> refresh records`

Verification:

`claimed identity + query path -> load enrolled templates -> extract query -> score each template -> choose maximum -> threshold decision -> display result`

## Error handling

Validation occurs before expensive extraction. Buttons are temporarily disabled while processing. Database operations use transactions. Errors are reported in Chinese and the application returns to an interactive state. Dataset files and source images are never modified or copied into the repository.

## Testing

- Service tests use a real temporary SQLite database and injected deterministic extractors.
- UI tests run with the Qt offscreen platform and verify all four modes, readable Chinese labels, TIFF filters, and service result presentation.
- Existing feature-analysis tests remain supported, with corrupted expected strings replaced by correct Chinese text.
- The complete unittest suite and a local CrossMatch enrollment/verification smoke test must pass before the implementation commit.

## Out of scope

This phase does not add 1:N identification, network accounts, cloud storage, fingerprint hardware integration, background worker infrastructure, or deep-learning models.
