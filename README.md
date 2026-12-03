# Damanhoor_TCAD
studio el carnaval



# 7agat na2sa:
### DONE
arora model temp dependence 
### DONE
vsat for electric field dependent moboility is missing (formula)


## BGN
BGN effect on electric field (ATALAS manual page 115 eq(3-47 and 3-48))

## field mobility 
Canali modification will be used when we solve the hydrodynamic (page 221 in ATLAS high field mobility) 
look at the driving force (electric field calculations page 221)
field mobility FVM (## DONE)


### DONE
## Tempreture sweep
the property assigner will need to call the physical equations at each temp step 

## silicon.py 
Sn_surface = Sp_surface = 1.0e3 is just an example it's a user input (silvaco defualt is 0)
C_direct = 1.0e-14 is just an example it's a user input (silvaco defualt is 0)
Generation constats needs to be reviewed


## ٍSolver 
Direct recob is in Gummel and isn't in Newton (Ai observation needs recheck)

# To be added 

## Fermi statstics 

## Schottky 
 
## Impact inoization 

## Guassian Doping (DONE)

## Hydrodynamic / Energy Balance solver
Set `hydrodynamic_electrons=True` (and/or `hydrodynamic_holes=True`) in `PhysicsConfig`. Then `'gummel'`, `'newton'` and `'gummel_newton'` solve the ATLAS energy balance model (HCTE). See `Damanhoor/docs/Hydrodynamic_Solver.md` and `Damanhoor/Examples/MOSFET_HYDRODYNAMIC.py`. Tests: `python Damanhoor/test/test_hydrodynamic.py`.
