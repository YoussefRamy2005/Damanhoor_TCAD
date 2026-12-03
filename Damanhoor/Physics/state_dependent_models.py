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
        
        # Reverse-engineer unscaled physical low-field mobilities on semiconductor edges
        # so Caughey-Thomas uses true mu_low_Si before applying the FVM semi_fraction.
        initial_VT = constants.SimState.VT

        self.semi_frac_x = getattr(adapter, 'edge_semi_frac_x', np.ones_like(adapter.Dn_x))
        mask_x = self.semi_frac_x > 0
        # self.semi_frac_x = np.ones_like(adapter.Dn_x) 
        self.mu_n_x_low = np.divide(adapter.Dn_x / initial_VT, self.semi_frac_x, out=np.zeros_like(adapter.Dn_x), where=mask_x)
        self.mu_p_x_low = np.divide(adapter.Dp_x / initial_VT, self.semi_frac_x, out=np.zeros_like(adapter.Dp_x), where=mask_x)

        if adapter.Ny > 1:
            self.semi_frac_y = getattr(adapter, 'edge_semi_frac_y', np.ones_like(adapter.Dn_y))
            # self.semi_frac_y = np.ones_like(adapter.Dn_y) 
            mask_y = self.semi_frac_y > 0
            self.mu_n_y_low = np.divide(adapter.Dn_y / initial_VT, self.semi_frac_y, out=np.zeros_like(adapter.Dn_y), where=mask_y)
            self.mu_p_y_low = np.divide(adapter.Dp_y / initial_VT, self.semi_frac_y, out=np.zeros_like(adapter.Dp_y), where=mask_y)
        else:
            self.semi_frac_y = None
            self.mu_n_y_low = None
            self.mu_p_y_low = None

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

        # 2. Update Mobilities using Caughey-Thomas, then apply FVM interface fraction
        mu_n_x = self.physics_engine.get_field_dependent_mobility(self.mu_n_x_low, E_x, carrier_type='n') * self.semi_frac_x
        mu_p_x = self.physics_engine.get_field_dependent_mobility(self.mu_p_x_low, E_x, carrier_type='p') * self.semi_frac_x

        if self.state.Ny > 1:
            mu_n_y = self.physics_engine.get_field_dependent_mobility(self.mu_n_y_low, E_y, carrier_type='n') * self.semi_frac_y
            mu_p_y = self.physics_engine.get_field_dependent_mobility(self.mu_p_y_low, E_y, carrier_type='p') * self.semi_frac_y
        else:
            mu_n_y = self.mu_n_y_low
            mu_p_y = self.mu_p_y_low

        # 3. Convert back to Diffusivities using the dynamic Thermal Voltage (Supports Temp Sweep)
        current_VT = constants.SimState.VT

        Dn_x = mu_n_x * current_VT
        Dn_y = mu_n_y * current_VT if mu_n_y is not None else None
        Dp_x = mu_p_x * current_VT
        Dp_y = mu_p_y * current_VT if mu_p_y is not None else None

        return Dn_x, Dn_y, Dp_x, Dp_y