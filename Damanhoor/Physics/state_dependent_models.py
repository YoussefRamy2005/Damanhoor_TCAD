# state_dependent_models.py

import numpy as np
from Physics import constants

# Import the pure physical model functions
from Physics.physics_engine import PhysicsEngine


class StateDependentModels:
    def __init__(self, state, config, adapter):
        """
        Initializes the state-dependent model updater.
        Extracts base low-field mobilities from the initial diffusivities 
        provided by the mesh generator.
        """
        self.state = state
        self.config = config
        self.physics_engine = PhysicsEngine(config)
        
        # Store per-side FVM weights and unscaled low-field mobilities so Caughey-Thomas
        # is evaluated on each sub-control volume before FVM averaging.
        initial_VT = constants.SimState.VT

        if hasattr(adapter, 'fvm_w1_x'):
            self.w1_x, self.w2_x = adapter.fvm_w1_x, adapter.fvm_w2_x
            self.mu_n1_x, self.mu_n2_x = adapter.fvm_mu_n1_x, adapter.fvm_mu_n2_x
            self.mu_p1_x, self.mu_p2_x = adapter.fvm_mu_p1_x, adapter.fvm_mu_p2_x
        else:
            self.w1_x = np.ones_like(adapter.Dn_x)
            self.w2_x = np.zeros_like(adapter.Dn_x)
            self.mu_n1_x, self.mu_n2_x = adapter.Dn_x / initial_VT, np.zeros_like(adapter.Dn_x)
            self.mu_p1_x, self.mu_p2_x = adapter.Dp_x / initial_VT, np.zeros_like(adapter.Dp_x)

        if adapter.Ny > 1:
            if hasattr(adapter, 'fvm_w1_y'):
                self.w1_y, self.w2_y = adapter.fvm_w1_y, adapter.fvm_w2_y
                self.mu_n1_y, self.mu_n2_y = adapter.fvm_mu_n1_y, adapter.fvm_mu_n2_y
                self.mu_p1_y, self.mu_p2_y = adapter.fvm_mu_p1_y, adapter.fvm_mu_p2_y
            else:
                self.w1_y = np.ones_like(adapter.Dn_y)
                self.w2_y = np.zeros_like(adapter.Dn_y)
                self.mu_n1_y, self.mu_n2_y = adapter.Dn_y / initial_VT, np.zeros_like(adapter.Dn_y)
                self.mu_p1_y, self.mu_p2_y = adapter.Dp_y / initial_VT, np.zeros_like(adapter.Dp_y)
        else:
            self.w1_y = self.w2_y = None
            self.mu_n1_y = self.mu_n2_y = None
            self.mu_p1_y = self.mu_p2_y = None

    def update_all_state_dependent_models(self, phi,n,p):
        """
        Updates all state-dependent models (mobility, diffusivity, recombination) 
        based on the current potential.
        This method modifies the state's arrays in place.
        """
        # 1. Update Transport Coefficients (Diffusivities)
        updated_Dn_x, updated_Dn_y, updated_Dp_x, updated_Dp_y = self.update_transport_coefficients(phi)
        
        self.state.Dn_x = updated_Dn_x
        self.state.Dn_y = updated_Dn_y
        self.state.Dp_x = updated_Dp_x
        self.state.Dp_y = updated_Dp_y

    def update_transport_coefficients(self, phi):
        """
        Calculates field-dependent diffusivities based on the current potential.
        Returns the updated Dn_x, Dn_y, Dp_x, Dp_y arrays.
        """
        # 1. Calculate Electric Fields on edges (|E| = |-dphi/dx|)
        E_x = np.divide(np.abs(phi[1:] - phi[:-1]), self.state.dx, out=np.zeros_like(self.state.dx), where=self.state.dx > 0)

        if self.state.Ny > 1:
            E_y = np.divide(np.abs(phi[self.state.Nx:] - phi[:-self.state.Nx]), self.state.dy, out=np.zeros_like(self.state.dy), where=self.state.dy > 0)
        else:
            E_y = 0

        # 2. Update Mobilities per sub-control volume using Caughey-Thomas, then FVM-average
        mu_n_x = (
            self.w1_x * self.physics_engine.get_field_dependent_mobility(self.mu_n1_x, E_x, carrier_type='n')
            + self.w2_x * self.physics_engine.get_field_dependent_mobility(self.mu_n2_x, E_x, carrier_type='n')
        )
        mu_p_x = (
            self.w1_x * self.physics_engine.get_field_dependent_mobility(self.mu_p1_x, E_x, carrier_type='p')
            + self.w2_x * self.physics_engine.get_field_dependent_mobility(self.mu_p2_x, E_x, carrier_type='p')
        )

        if self.state.Ny > 1:
            mu_n_y = (
                self.w1_y * self.physics_engine.get_field_dependent_mobility(self.mu_n1_y, E_y, carrier_type='n')
                + self.w2_y * self.physics_engine.get_field_dependent_mobility(self.mu_n2_y, E_y, carrier_type='n')
            )
            mu_p_y = (
                self.w1_y * self.physics_engine.get_field_dependent_mobility(self.mu_p1_y, E_y, carrier_type='p')
                + self.w2_y * self.physics_engine.get_field_dependent_mobility(self.mu_p2_y, E_y, carrier_type='p')
            )
        else:
            mu_n_y = None
            mu_p_y = None

        # 3. Convert back to Diffusivities using the dynamic Thermal Voltage (Supports Temp Sweep)
        current_VT = constants.SimState.VT

        Dn_x = mu_n_x * current_VT
        Dn_y = mu_n_y * current_VT if mu_n_y is not None else None
        Dp_x = mu_p_x * current_VT
        Dp_y = mu_p_y * current_VT if mu_p_y is not None else None

        return Dn_x, Dn_y, Dp_x, Dp_y