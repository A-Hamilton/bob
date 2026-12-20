# Optional STEP inspection

Use this local, read-only helper to check the solid bodies in a STEP file before
deciding how to use it in Bob. It prints JSON with entity counts, the volume
(mm³) and centre of mass (mm) of each placed solid, and the types and parameters
of its faces. Passing a point adds the nearest trimmed face and its distance
in millimetres. Assembly occurrences are reported separately.

Install the OpenCascade bindings in an isolated Python environment:

```sh
python3 -m venv .venv-cad
. .venv-cad/bin/activate
python -m pip install "cadquery-ocp>=8,<9"
python tools/bob_cad.py part.step
python tools/bob_cad.py assembly.step --point 40 5 0
```

This does not require a Bob executable, change the STEP file, or add a
dependency to the normal Bob build. It is not a STEP exporter, mesh converter,
or machining validation tool. It accepts self-contained STEP files with closed
solid bodies, up to 32 MiB. External document entities, loose surfaces and
invalid topology are rejected. Use it on local files you trust; it does not
sandbox the native STEP reader.

Run the optional tests with `python bench/test_cad_inspect.py` from the
repository root with the same bindings installed.
