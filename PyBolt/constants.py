import numpy as np

# Physical constants and conversion units

# Planck mass
MPL = 1.2209e+19 # [GeV]
# Zeta function of 3
Zeta3 = 1.20205690315959 # (~ 1.20206)

# Fine structure constant
a_el = 1.0/137.035999084 # [1]
# Electric charge
e_g = np.sqrt(a_el*4*np.pi) # [1]

# GeV in cm
cmToGeV = 5.06e+13 # [GeV**-1]
# GeV in seconds
sToGeV = 1.52e+24 # [GeV**-1]


# Entropy density today, at T_0 = 2.7255 K
S0_TODAY = 2891.2 # [cm**-3]
# Critical density today divided by h^2
RHO_CRIT_OVER_H2 = 1.05368e-5 # [GeV cm**-3]

# 1 GeV^-2 (times c) in cm^3/s, for converting quoted <sigma v>
CM3_PER_S_IN_GEV_MINUS2 = 1.1674e-17 # [cm**3 s**-1 per GeV**-2]
