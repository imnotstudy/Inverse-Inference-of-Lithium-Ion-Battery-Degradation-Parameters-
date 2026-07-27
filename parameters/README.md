# Prada2013 Parameter Set

`Prada2013.py` is based on the PyBaMM Prada2013 parameter set for an LFP cell. The parameter set was extended and tuned for this study to better fit the MATR battery cycling dataset.

The benchmark loads this local file before applying the case-specific parameter replacements defined in `configs/benchmark.yaml`. These replacements include the fitted SEI and lithium-plating parameters, cell capacity, current, and initial electrode concentrations.

Use the local parameter set through the benchmark configuration:

```yaml
study:
  parameter_values_file: parameters/Prada2013.py
```

The PyBaMM built-in parameter set loaded by `pybamm.ParameterValues("Prada2013")` does not contain all of the study-specific degradation parameters and should not be substituted for this local version when reproducing the study.
