# Fingerprint Verification UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add enrollment, 1:1 verification, and local record management to the existing PyQt5 feature-analysis window while preserving its established card-based appearance.

**Architecture:** A focused `FingerprintService` owns extraction, database calls, and best-score selection. `main.py` remains the desktop view/controller, creates the service lazily, and switches four content panels inside the existing visual shell. SQLite remains the persistence boundary and all runtime files stay outside Git.

**Tech Stack:** Python 3.10, PyQt5 5.15.11, OpenCV 4.10, NumPy 2.2, scikit-image 0.25, standard-library SQLite and unittest.

---

## File map

- Create `fingerprint/service.py`: enrollment and verification use cases.
- Create `test_fingerprint_service.py`: service behavior with temporary SQLite and injected extractor.
- Modify `main.py`: readable Chinese UI, four mode buttons, enrollment/verification/record panels, handlers.
- Modify `test_main_ui.py`: shell, mode switching, TIFF filters, handler presentation.
- Modify `.gitignore`: local database and runtime cache exclusions.
- Modify `README.md`: concise application start and enrollment/verification instructions.

### Task 1: Enrollment and verification service

**Files:**
- Create: `fingerprint/service.py`
- Create: `test_fingerprint_service.py`

- [ ] **Step 1: Write failing enrollment and verification tests**

```python
class FingerprintServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.database = FingerprintDatabase(Path(self.temp.name) / "fingerprints.db")
        self.templates = {
            "one.tif": template_with_descriptor(0.0),
            "two.tif": template_with_descriptor(0.0),
            "query.tif": template_with_descriptor(0.001),
        }
        self.service = FingerprintService(
            self.database, extractor=lambda path: self.templates[str(path)]
        )

    def test_enroll_requires_exactly_two_images(self):
        with self.assertRaisesRegex(ValueError, "two fingerprint images"):
            self.service.enroll("001", "Alice", "right_index", ["one.tif"])

    def test_enroll_stores_two_templates(self):
        self.service.enroll("001", "Alice", "right_index", ["one.tif", "two.tif"])
        self.assertEqual(len(self.database.get_templates("001", "right_index")), 2)

    def test_verify_returns_best_enrolled_score(self):
        self.service.enroll("001", "Alice", "right_index", ["one.tif", "two.tif"])
        result = self.service.verify("001", "right_index", "query.tif")
        self.assertTrue(result.accepted)
        self.assertEqual(result.template_count, 2)

    def test_verify_rejects_missing_enrollment(self):
        with self.assertRaisesRegex(LookupError, "No enrolled fingerprint"):
            self.service.verify("404", "right_index", "query.tif")
```

- [ ] **Step 2: Run the service tests and verify RED**

Run: `python -m unittest -v test_fingerprint_service.py`

Expected: import failure for `fingerprint.service`.

- [ ] **Step 3: Implement the minimal service**

```python
@dataclass(frozen=True)
class VerificationResult:
    score: float
    accepted: bool
    matched_count: int
    template_count: int
    threshold: float


class FingerprintService:
    def __init__(self, database, extractor=extract_template, threshold=DEFAULT_THRESHOLD):
        self.database = database
        self.extractor = extractor
        self.threshold = threshold

    def enroll(self, person_id, name, finger_id, image_paths):
        paths = tuple(image_paths)
        if len(paths) != 2:
            raise ValueError("Enrollment requires exactly two fingerprint images")
        for path in paths:
            template = self.extractor(path)
            self.database.enroll(person_id, name, finger_id, template, str(path))

    def verify(self, person_id, finger_id, query_path):
        references = self.database.get_templates(person_id, finger_id)
        if not references:
            raise LookupError("No enrolled fingerprint for this person and finger")
        query = self.extractor(query_path)
        best = max(
            (match_templates(reference, query, self.threshold) for reference in references),
            key=lambda result: result.score,
        )
        return VerificationResult(
            best.score, best.accepted, best.matched_count,
            len(references), self.threshold,
        )

    def list_enrollments(self):
        return self.database.list_enrollments()

    def delete_finger(self, person_id, finger_id):
        return self.database.delete_finger(person_id, finger_id)
```

- [ ] **Step 4: Run service and regression tests**

Run: `python -m unittest -v test_fingerprint_service.py test_fingerprint_database.py test_fingerprint_matcher.py`

Expected: all tests pass.

- [ ] **Step 5: Commit the service**

```powershell
git add fingerprint/service.py test_fingerprint_service.py
git commit -m "feat: add fingerprint enrollment service"
```

### Task 2: Preserve the original shell and add mode switching

**Files:**
- Modify: `main.py`
- Modify: `test_main_ui.py`

- [ ] **Step 1: Write failing shell and mode tests**

```python
def test_window_uses_readable_chinese_and_four_modes(self):
    self.assertEqual(self.window.windowTitle(), "\u6307\u7eb9\u8eab\u4efd\u9a8c\u8bc1\u7cfb\u7edf")
    self.assertEqual(self.window.mode_buttons.keys(), {
        "analysis", "enroll", "verify", "records"
    })
    self.assertEqual(self.window.content_stack.count(), 4)


def test_switch_mode_changes_content_without_replacing_header(self):
    header = self.window.header
    self.window.switch_mode("verify")
    self.assertIs(self.window.header, header)
    self.assertIs(self.window.content_stack.currentWidget(), self.window.verify_page)
```

Update the existing title assertion to `"\u6307\u7eb9\u8eab\u4efd\u9a8c\u8bc1\u7cfb\u7edf"` (readable value: Fingerprint Identity Verification System).

- [ ] **Step 2: Run UI tests and verify RED**

Run: `python -m unittest -v test_main_ui.py`

Expected: failures for missing `mode_buttons`, `content_stack`, and readable title.

- [ ] **Step 3: Build the shared shell and four pages**

Add `QButtonGroup`, `QComboBox`, `QFormLayout`, `QStackedWidget`, `QTableWidget`, and `QHeaderView` imports. In `set_ui`, retain the existing header card and styles, then add:

```python
self.mode_buttons = {}
mode_row = QHBoxLayout()
for key, label in (
    ("analysis", "\u7279\u5f81\u5206\u6790"),
    ("enroll", "\u6307\u7eb9\u767b\u8bb0"),
    ("verify", "\u8eab\u4efd\u9a8c\u8bc1"),
    ("records", "\u8bb0\u5f55\u7ba1\u7406"),
):
    button = QPushButton(label)
    button.setCheckable(True)
    button.clicked.connect(lambda checked, name=key: self.switch_mode(name))
    self.mode_buttons[key] = button
    mode_row.addWidget(button)

self.content_stack = QStackedWidget()
self.analysis_page = self.create_analysis_page()
self.enroll_page = self.create_enroll_page()
self.verify_page = self.create_verify_page()
self.records_page = self.create_records_page()
self.pages = {
    "analysis": self.analysis_page,
    "enroll": self.enroll_page,
    "verify": self.verify_page,
    "records": self.records_page,
}
for page in self.pages.values():
    self.content_stack.addWidget(page)
root.addLayout(mode_row)
root.addWidget(self.content_stack, 1)
self.switch_mode("analysis")
```

Implement mode switching without recreating widgets:

```python
def switch_mode(self, mode):
    page = self.pages[mode]
    self.content_stack.setCurrentWidget(page)
    for key, button in self.mode_buttons.items():
        button.setChecked(key == mode)
    if mode == "records":
        self.refresh_records()
```

Move the current image and result cards into `create_analysis_page` without changing `raw_img`, `ske_img`, `fea_img`, `textbox1`, or `textbox2`.

- [ ] **Step 4: Restore every user-facing Chinese string and TIFF filter**

Use these exact core strings:

```python
self.setWindowTitle("\u6307\u7eb9\u8eab\u4efd\u9a8c\u8bc1\u7cfb\u7edf")
self.status_label.setText("\u7b49\u5f85\u9009\u62e9\u56fe\u50cf")
image_filter = "\u56fe\u50cf\u6587\u4ef6 (*.bmp *.png *.jpg *.jpeg *.tif *.tiff);;\u6240\u6709\u6587\u4ef6 (*)"
```

Restore card titles `\u539f\u59cb\u56fe\u50cf`, `\u9aa8\u67b6\u56fe\u50cf`, `\u7279\u5f81\u56fe\u50cf`, `\u7ec8\u7ed3\u70b9\u7279\u5f81`, and `\u5206\u53c9\u70b9\u7279\u5f81`. Preserve Unicode-safe `read_image` and `write_image`.

- [ ] **Step 5: Run UI and full tests**

Run: `python -m unittest -v test_main_ui.py`

Expected: UI tests pass in offscreen mode.

Run: `python -m unittest -v`

Expected: all tests pass.

- [ ] **Step 6: Commit the visual shell**

```powershell
git add main.py test_main_ui.py
git commit -m "feat: add fingerprint system modes"
```

### Task 3: Enrollment and verification UI handlers

**Files:**
- Modify: `main.py`
- Modify: `test_main_ui.py`

- [ ] **Step 1: Write failing handler tests with an injected service**

```python
def test_enrollment_handler_sends_two_paths_to_service(self):
    service = Mock()
    self.window._service = service
    self.window.enroll_person_id.setText("001")
    self.window.enroll_name.setText("Alice")
    self.window.enroll_finger_id.setCurrentText("right_index")
    self.window.enrollment_paths = ["one.tif", "two.tif"]
    self.window.enroll_current_finger()
    service.enroll.assert_called_once_with(
        "001", "Alice", "right_index", ["one.tif", "two.tif"]
    )


def test_verification_handler_displays_result(self):
    self.window._service = Mock()
    self.window._service.verify.return_value = VerificationResult(
        score=0.092, accepted=True, matched_count=46,
        template_count=2, threshold=0.026,
    )
    self.window.verify_person_id.setText("001")
    self.window.verify_finger_id.setCurrentText("right_index")
    self.window.verification_path = "query.tif"
    self.window.verify_current_finger()
    self.assertIn("\u9a8c\u8bc1\u901a\u8fc7", self.window.verify_result.text())
    self.assertIn("0.092", self.window.verify_score.text())
```

Patch `QMessageBox` methods in error-path tests so modal dialogs never block offscreen runs.

- [ ] **Step 2: Run targeted UI tests and verify RED**

Run: `python -m unittest -v test_main_ui.MainWindowTests.test_enrollment_handler_sends_two_paths_to_service test_main_ui.MainWindowTests.test_verification_handler_displays_result`

Expected: missing enrollment and verification widgets/handlers.

- [ ] **Step 3: Add lazy service creation and runtime database path**

```python
def get_service(self):
    if self._service is None:
        database_path = os.path.join(self.base_dir, "data", "fingerprints.db")
        self._database = FingerprintDatabase(database_path)
        self._service = FingerprintService(self._database)
    return self._service
```

Initialize `_service`, `_database`, `enrollment_paths`, and `verification_path` in `__init__`. Close `_database` in `closeEvent` when it exists.

- [ ] **Step 4: Implement image selection and enrollment**

Use one shared file filter including TIFF. Store two selected absolute paths and show their filenames in the two upload cards. Validate fields before calling the service:

```python
def enroll_current_finger(self):
    try:
        self.get_service().enroll(
            self.enroll_person_id.text().strip(),
            self.enroll_name.text().strip(),
            self.enroll_finger_id.currentText(),
            self.enrollment_paths,
        )
    except Exception as error:
        QMessageBox.warning(self, "\u767b\u8bb0\u5931\u8d25", str(error))
        return
    self.enroll_status.setText("\u6307\u7eb9\u767b\u8bb0\u5df2\u4fdd\u5b58")
    self.refresh_records()
```

- [ ] **Step 5: Implement query selection and verification presentation**

```python
def verify_current_finger(self):
    if not self.verification_path:
        QMessageBox.warning(self, "\u9a8c\u8bc1\u5931\u8d25", "\u8bf7\u9009\u62e9\u5f85\u9a8c\u8bc1\u6307\u7eb9\u56fe\u50cf")
        return
    try:
        result = self.get_service().verify(
            self.verify_person_id.text().strip(),
            self.verify_finger_id.currentText(),
            self.verification_path,
        )
    except Exception as error:
        QMessageBox.warning(self, "\u9a8c\u8bc1\u5931\u8d25", str(error))
        return
    self.verify_result.setText("\u8eab\u4efd\u9a8c\u8bc1\u901a\u8fc7" if result.accepted else "\u8eab\u4efd\u9a8c\u8bc1\u672a\u901a\u8fc7")
    self.verify_score.setText(
        f"\u5339\u914d\u5206\u6570 {result.score:.3f} \u00b7 \u9608\u503c {result.threshold:.3f} \u00b7 {result.template_count} \u4e2a\u767b\u8bb0\u6a21\u677f"
    )
```

Disable the action button during each service call and restore it in `finally`.

- [ ] **Step 6: Run targeted and full tests**

Run: `python -m unittest -v test_main_ui.py test_fingerprint_service.py`

Expected: all handler and service tests pass.

Run: `python -m unittest -v`

Expected: all tests pass.

- [ ] **Step 7: Commit enrollment and verification UI**

```powershell
git add main.py test_main_ui.py
git commit -m "feat: connect fingerprint enrollment and verification UI"
```

### Task 4: Record management and runtime exclusions

**Files:**
- Modify: `main.py`
- Modify: `test_main_ui.py`
- Modify: `.gitignore`

- [ ] **Step 1: Write failing record refresh and deletion tests**

```python
def test_refresh_records_populates_table(self):
    self.window._service = Mock()
    self.window._service.list_enrollments.return_value = [
        Enrollment("001", "Alice", "right_index", 2)
    ]
    self.window.refresh_records()
    self.assertEqual(self.window.records_table.rowCount(), 1)
    self.assertEqual(self.window.records_table.item(0, 0).text(), "001")


def test_delete_selected_record_calls_service(self):
    self.window._service = Mock()
    self.window.populate_records([Enrollment("001", "Alice", "right_index", 2)])
    self.window.records_table.selectRow(0)
    with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
        self.window.delete_selected_record()
    self.window._service.delete_finger.assert_called_once_with("001", "right_index")
```

- [ ] **Step 2: Run record tests and verify RED**

Run: `python -m unittest -v test_main_ui.MainWindowTests.test_refresh_records_populates_table test_main_ui.MainWindowTests.test_delete_selected_record_calls_service`

Expected: missing table population and deletion methods.

- [ ] **Step 3: Implement table population and confirmed deletion**

```python
def populate_records(self, records):
    self.records_table.setRowCount(len(records))
    for row, record in enumerate(records):
        values = (record.person_id, record.name, record.finger_id, str(record.template_count))
        for column, value in enumerate(values):
            self.records_table.setItem(row, column, QTableWidgetItem(value))


def refresh_records(self):
    if self._service is None:
        self.records_table.setRowCount(0)
        return
    self.populate_records(self.get_service().list_enrollments())


def delete_selected_record(self):
    row = self.records_table.currentRow()
    if row < 0:
        return
    person_id = self.records_table.item(row, 0).text()
    finger_id = self.records_table.item(row, 2).text()
    if QMessageBox.question(self, "\u5220\u9664\u767b\u8bb0", "\u786e\u8ba4\u5220\u9664\u6240\u9009\u6307\u7eb9\u767b\u8bb0\uff1f") != QMessageBox.Yes:
        return
    self.get_service().delete_finger(person_id, finger_id)
    self.refresh_records()
```

- [ ] **Step 4: Ignore only runtime database artifacts**

Append to `.gitignore`:

```gitignore
# Local fingerprint runtime data
data/*.db
data/*.db-*
.fingerprint_cache/
```

Do not ignore or remove `save_img/`.

- [ ] **Step 5: Run full tests and inspect tracked files**

Run: `python -m unittest -v`

Expected: all tests pass.

Run: `git status --short` and `git check-ignore -v data/fingerprints.db`

Expected: database path is ignored and `save_img/` has no deletion.

- [ ] **Step 6: Commit record management**

```powershell
git add main.py test_main_ui.py .gitignore
git commit -m "feat: add fingerprint record management"
```

### Task 5: Runtime documentation and end-to-end verification

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update the concise run instructions**

Use this content structure:

```markdown
# Fingerprint Recognition

## Run

```powershell
python -m pip install -r requirements.txt
python main.py
```

Use **Fingerprint Enrollment** to save two images for one person/finger, then use **Identity Verification** to compare a query image. Local records are stored in `data/fingerprints.db`.
```

- [ ] **Step 2: Run automated verification**

Run: `python -m unittest -v`

Expected: all tests pass with zero failures.

Run: `python -m compileall -q fingerprint main.py`

Expected: exit code 0.

Run: `git diff --check`

Expected: no output.

- [ ] **Step 3: Run a local CrossMatch service smoke test**

Use a temporary database. Enroll scans 1 and 2 for one `(person_id, finger_id)`, verify scan 3 as genuine, then verify another finger as impostor. Expected: genuine accepted, impostor rejected for the selected smoke pair; no database is written under the repository.

- [ ] **Step 4: Launch the application for a visual smoke check**

Run: `python main.py`

Verify: the original-style header and cards remain visible, all four modes switch, Chinese text is readable, and the window closes without an exception.

- [ ] **Step 5: Commit documentation**

```powershell
git add README.md
git commit -m "docs: update fingerprint system run instructions"
```

- [ ] **Step 6: Review branch readiness**

Run: `git status --short --branch` and `git log --oneline main..HEAD`.

Expected: clean feature branch containing the service, calibrated matcher, four-mode UI, tests, and documentation; no dataset, SQLite database, cache, or temporary preview files tracked.
