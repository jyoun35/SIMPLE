# constants for SA turbulence model from original paper
cb1 = 0.1355
cb2 = 0.622

ct3 = 0.0 # set equal to zero for SA-noft2
ct4 = 0.5

sigma = 2/3
kappa = 0.41

cw1 = cb1/kappa**2 + (1+cb2)/sigma
cw2 = 0.3
cw3 = 2

cnu1 = 7.1
cprod = 2