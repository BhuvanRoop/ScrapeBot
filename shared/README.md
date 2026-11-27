# Shared report logic

`extractionOptions.js` validates upload selections for both frontend and backend.
The upload page defaults to dissolution and accepts removable batch-number inputs;
assay additionally requires removable component-name inputs. At least one batch
and, for assay, one component are required. Selections travel with the multipart
upload, are used by the Python extractor, and are persisted alongside Variables.
Explicit `reportType` controls prefill; old Variables records still use detection.
Editing selections clears the previous extraction preview to prevent stale saves.

The Reports page defaults to dissolution and offers an assay/dissolution selector.
List queries, dynamic suggestions and PDF/Excel downloads share the same type
filter. Dissolution queries include records whose type was historically omitted.
After saving assay drafts, navigation opens the Reports page with assay selected.
Calculation fields, mapping and formula rules do not depend on these filter controls.

Assay reports use `assay.js` and `assayLayout.js` alongside dissolution reports.
The extractor preserves each assay reading's `component`, including single-
component assay summaries, and ignores chromatograms and blank sample rows.
Assay prefill groups documented hyphen names and legacy underscore names by
batch ID; stability conditions and repeated injections stay as separate test rows
within that batch. Batch and test counts are dynamic. Each component with
reference standards retains five STD-1 slots, two STD-2 slots and all brackets.
Components without reference standards remain in Variables and
`excludedReadings`; reference data is never invented.

The assay-template-v1 engine follows the supplied calculation sheets: STD-1 mean
ROUND(...,0), STD-2 mean ROUND(...,1), similarity ROUND(...,2), assay results and
statistics at one decimal. Standard weights use Ws, V1-V5, AW, LC, P and Ws2;
each test uses sampleWeight and V6-V12. Sorbic bracket RSD deliberately follows
the provided asymmetric numerator/denominator ranges. Missing inputs leave
results unavailable; no workbook weights are silently assumed. AssayReport uses
the reports collection and the same list, filters, deletion and export endpoints.
The form, save controller and Mongoose validation enforce one AREA per required
component in each reviewed test and complete numeric inputs. Exact decimal
arithmetic is used for assay ratios and result means, including half-up rounding
at decimal ties. Backend recalculation ignores stale client results.

The common assay mapping editor can create an empty batch draft, move one
reading or a whole test, review its AREA/component/test name, and delete drafts.
Deleted drafts return their test readings to the unassigned pool; their source
extraction remains unchanged. New drafts copy common reference values but start
without tests. Standards and brackets are excluded from reassignment. Reference
AREA edits propagate to unsaved drafts and lock once an assay report is saved.
Each test reading carries its original Variables subdocument ID or array index
as `sourceKey`; the backend validates it against this extraction's test pool.
It rejects foreign, duplicated and already-saved source keys. A partial unique
index on extraction ID and `readingKeys` also protects concurrent assignments.
Saved reports retain reviewed batch labels, test names and source identity.
Assay PDF exports add continuation pages for larger test sets; the existing
dissolution two-page export rule is unchanged.

This folder is used by the React frontend and Express backend. Include `shared/`
alongside `backend/` when deploying the backend; it has no npm dependencies.

`dissolution.js` calculates Dn with decimal integer arithmetic, rounding the final
result to one decimal place as in the supplied sheet. Missing formula inputs leave
Dn blank. The backend recalculates all results before saving and when loading or
exporting existing reports, independently of client values. Reading old reports
does not modify them in the database.

New report submissions require positive P, Ws, V1-V5, Tv, L and S.A. values,
plus nonblank Analysed by and Checked by names. These rules are enforced in
the form and Mongoose schema. Other metadata and sign-off dates remain optional.
New report submissions also require Standard Solution-2 injections 1 and 2 and
positive Standard-2 P, Ws, V1, V2 and V3. `standard2` stores its readings, exact
average and separate `weightsAndDilutions`. Prefill shares both standard
preparations across batches; the raw Variables array already retains both names.
Missing Standard-2 injections appear as empty inputs and duplicates remain
visible for review. The form and backend reject incomplete new submissions.

`similarityFactor` = (STD-2 average / STD-1 average) * (STD-1 Ws / STD-2 Ws).
The supplied formula uses AREA averages and weights only; P and dilution fields
are recorded separately and are not extra multipliers in this formula. Five
Standard-1 and two Standard-2 readings are used for their exact averages, then
only the final factor is rounded half-up to two decimals. It recalculates on
input changes, before saving and when loading/exporting. Invalid/missing inputs
leave it blank. Historical reports without Standard-2 remain readable with
blank Standard-2 fields; new data is not invented or written back when viewing.
`batchNo` is the editable, reviewed label used in report displays and exports;
`sourceBatchNo` preserves the original extracted label for source validation.
`reportNames.js` recognizes the documented and legacy standard, bracket,
dissolution and assay names. Dissolution prefill uses a `sourceReportKey` for each
batch/condition/pack combination; it remains stable when a batch label is edited.
This key also identifies the exact report in the common mapping editor. The
condition and pack are prefilled from names but editable; the reviewed form entry,
including an explicitly blank entry, is saved and displayed/exported. Editing it
does not change the original source key. Condition and pack are displayed and exported, so separate stability readings never share
an observation cell accidentally. Component-labelled assay records use their
own calculation workflow rather than fabricated dissolution time points.

All report dates use DD-MM-YYYY in editable fields, saved sheets, filter
suggestions and downloads. The reusable DateInput intentionally uses a text input
to avoid native date controls requiring ISO values or changing format by locale.
The frontend and backend validate calendar dates and normalize valid date-only
values to ISO for storage and queries; reviewed pack values are never replaced
with labels parsed from the extraction when saving or reading a saved report.

`calculateReportResults` also calculates correction factors (`Dn * 10 / Tv`,
using the workbook's 10 mL withdrawal), and corrected results (current Dn plus
each earlier time point's correction for the same unit). Time points are compared
chronologically across minutes and hours. Exact Dn ratios feed every correction;
the one-decimal Dn text and three-decimal factor text are display values only.
Each earlier withdrawal is included once, including at 24 hours. The first
corrected result is the unrounded Dn rounded to a whole number.

Corrected unit values are explicitly rounded half-up to whole numbers before
calculation/storage, matching `ROUND(Dn + earlier corrections, 0)` in the actual
source workbook (Sheet1, C72:H77). AVG/MIN/MAX/sample %RSD use those six rounded
unit values. AVG retains its fractional mean and displays a whole number; %RSD
displays two decimals. Excel exports store the same values. Unused unit references produce zero, exactly
as the workbook's formulas do, and participate in those statistics. The raw test
AREA and Dn cells for unused units stay blank. Missing necessary inputs for a
measured unit keep dependent calculations blank rather than becoming zero.

Standard %RSD uses the five complete standard readings. Each B.Standard %RSD
uses those same five readings plus that single B.Standard AREA, exactly as
`STDEV(standards, bracket) * 100 / AVERAGE(standards, bracket)` in Excel.
Bracket %RSD rounds directly to a whole number (.5 and above up), without first
rounding to two decimals. This whole-number result is saved and used in the form,
saved reports and PDF/Excel exports. Standard and corrected-result %RSD retain
two decimals. Missing required readings leave bracket %RSD blank. The bracket
formula and definitions are displayed with the Dn formula and included in exports.

`reportLayout.js` provides field names and table definitions used by the report
display and PDF/Excel exports. Each Excel report occupies its own worksheet.
Each PDF report occupies two A4 pages: page 1 includes both standards and all
time points in the Test AREA and Dn tables; page 2 includes all correction
factors, corrected results and sign-off. The exporter measures the complete
layout and tightens row spacing when needed instead of splitting after a fixed
number of rows. Content that cannot fit readably is rejected rather than
truncated. Export endpoints apply
the same product, batch and analysis-date filter as the report list.
