# Repository instructions

- Treat each `.ipynb` notebook as its sole source of truth.
- Do not create or retain a separate notebook builder or generator script that duplicates a
  notebook's cells, prose, or structure. Maintaining both creates competing sources of truth.
- Edit notebooks directly with notebook-safe tools such as Jupyter or `nbformat`, then execute
  them from top to bottom before handing them off.
- Put reusable calculations in `utils/` and cover them with focused tests in `tests/`; keep the
  reader-facing narrative in the notebook itself.
