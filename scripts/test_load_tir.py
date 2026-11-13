### SCRIPT TO TEST THE load_tir FUNCTION ###

from utils.load_tir import load_tir

tir_path = "data/tir/GP3_Front.tir"
data = load_tir(tir_path)

print(data.keys())  # dict_keys(['MDI_HEADER', 'UNITS', 'MODEL', 'DIMENSION', ...])

print(data["MODEL"]["PROPERTY_FILE_FORMAT"])  # 'PAC2002'
print(data["LONGITUDINAL_COEFFICIENTS"]["PCX1"])  # 1.6
print(data["SCALING_COEFFICIENTS"]["LMUX"])       # 1.0

# For a table-like section such as [SHAPE]:
shape_rows = data["SHAPE"].get("_data", [])
print(shape_rows[:3])
