# Shared report logic

This folder is used by the React frontend and Express backend. Include `shared/`
alongside `backend/` when deploying the backend; it has no npm dependencies.

`dissolution.js` calculates Dn with decimal integer arithmetic, rounding the final
result to one decimal place as in the supplied sheet. Missing formula inputs leave
Dn blank. The backend recalculates Dn before saving, independently of client values.

`reportLayout.js` provides field names and table definitions used by the report
display and PDF/Excel exports. Each Excel report occupies its own worksheet; PDF
reports include observation and corrected-result pages. Export endpoints apply
the same product, batch and analysis-date filter as the report list.
