---
name: Bug report
about: Something does not work as documented
title: ""
labels: bug
assignees: ""
---

**What happened**

A clear description of the problem, and what you expected instead.

**Minimal reproducer**

A short, self-contained script that shows the problem (small sizes, fixed keys), and its full output, including the
traceback or warnings:

```python
import jax
import numpy as np
import tiltax

jax.config.update("jax_enable_x64", True)  # remove if the problem occurs in float32 only

...
```

**Environment**

The output of:

```python
import jax, tiltax
print(tiltax.__version__)
jax.print_environment_info()
```

and the device (CPU or GPU model).

**Anything else**

For example whether the problem occurs under `jit`/`vmap` only, in float32 only, or only for some inputs.
