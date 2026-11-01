from DC_Suite.DC_Sweep import DCSweep

class MultiSweep:
    def __init__(self, adapter, solving_method, physics_engine):
        # Instantiate the single-sweep engine once
        self.single_sweeper = DCSweep(adapter, solving_method, physics_engine)
        self.adapter = adapter
        
    def extract_family_of_curves(self, stepped_contact, step_values, swept_contact, sweep_range):
        family_results = {}
        
        # 1. Obtain the 0V Thermal Equilibrium base state here
        base_state = self._get_equilibrium_state()
        
        for step_val in step_values:
            # 2. Flush history before stepping the static contact
            self.single_sweeper.flush_history()
            
            # 3. Ramp the static contact (e.g., Gate) to the target step_val
            # (Requires updating DCSweep to accept a starting_state argument)
            step_results = self.single_sweeper.run_sweep(
                contact_name=stepped_contact,
                v_start=0.0,
                v_stop=step_val,
                starting_state=base_state 
            )
            
            # Extract the converged state to use as the launchpad for the main sweep
            launchpad_state = step_results[-1]['state_data']
            
            # 4. Flush history before switching to the swept contact
            self.single_sweeper.flush_history()
            
            # 5. Ramp the main contact (e.g., Drain)
            main_results = self.single_sweeper.run_sweep(
                contact_name=swept_contact,
                v_start=sweep_range[0],
                v_stop=sweep_range[1],
                starting_state=launchpad_state
            )
            
            # 6. Store the results for this specific step value
            family_results[step_val] = main_results
            
        return family_results