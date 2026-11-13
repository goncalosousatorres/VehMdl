### SCRIPT TO TEST THE ENVIRONMENT SETUP ###

import casadi as ca
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

print("✅ CasADi version:", ca.__version__)
print("✅ NumPy version:", np.__version__)
print("✅ Matplotlib version:", mpl.__version__)

# Quick CasADi test
x = ca.MX.sym("x")
f = ca.Function("f", [x], [x**2 + 3*x + 1])
print("✅ f(2) =", f(2))

# Quick NumPy test
a = np.linspace(0, 10, 100)
b = np.sin(a)
print("✅ NumPy sin test passed")

# Quick Matplotlib test (non-blocking)
plt.plot(a, b)
plt.title("Sanity Plot")
plt.savefig("sanity_plot.png")
print("✅ Plot saved as sanity_plot.png")
