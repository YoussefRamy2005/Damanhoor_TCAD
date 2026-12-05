import csv
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from Physics.constants import current_depth_factor


LATEST_RUN = Path(__file__).resolve().parents[1] / "output" / "latest_run.npz"


def _json_number(value):
    """Convert NumPy scalars when serializing archived settings."""

    if isinstance(value, np.generic):
        return value.item()

    raise TypeError(f"Archive settings cannot store values of type {type(value).__name__}.")


def save_sweep_csv(filename, results):
    """Save contact biases, currents, charges and convergence data at each bias point."""

    # Use a fixed contact order so the headers match every saved row.
    contacts = list(results[0]["terminal_currents"])
    header = ["Sweep voltage (V)", "Requested point", "Solver", "Iterations", "Poisson residual (C/cm)",
              "Scaled electron residual", "Scaled hole residual"]

    for name in contacts:
        header.extend((f"{name} voltage (V)", f"{name} current (A/cm)", f"{name} charge (C/cm)"))

    with open(filename, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(header)

        for point in results:

            # Record the sweep step and its convergence measures before the per-contact quantities.
            row = [point["voltage"], point["requested"], point.get("solver", ""), point["iterations"], point["charge_residual"],
                   point["electron_residual"], point["hole_residual"]]

            for name in contacts:
                row.extend((point["state_data"].applied_voltages[name], point["terminal_currents"][name],
                            point["terminal_charge"][name]))

            writer.writerow(row)


def save_latest_run(mesher, results, metadata):
    """Publish a complete run for the standalone plotter."""

    LATEST_RUN.parent.mkdir(parents=True, exist_ok=True)

    # Write beside the destination and replace it only after the archive is complete.
    with NamedTemporaryFile(dir=LATEST_RUN.parent, suffix=".npz", delete=False) as archive:
        temporary = Path(archive.name)

    try:
        save_sweep_states(temporary, mesher, results, metadata)
        temporary.replace(LATEST_RUN)
    finally:
        temporary.unlink(missing_ok=True)

    return LATEST_RUN


def save_sweep_states(filename, mesher, results, metadata=None):
    """Save the tagged mesh, bias history and nodal solutions in a NumPy archive."""

    if not results:
        raise ValueError("A saved sweep needs at least one bias point.")

    states = [point["state_data"] for point in results]
    config = states[0].physics_config

    if any(state.mesher is not mesher or state.physics_config != config for state in states):
        raise ValueError("All saved bias points must share the supplied mesh and physics settings.")

    contacts = [contact["name"] for contact in mesher.contacts]

    # Edge endpoints refer to dense node rows, just like the triangle connectivity.
    contact_edges, edge_contacts = [], []

    for contact in mesher.contacts:
        for edge_id in contact["edge_ids"]:
            contact_edges.append(mesher.edges[edge_id]["nodes"])
            edge_contacts.append(contact["name"])

    # Keep the normal integer representation. Decimal text preserves larger external
    # IDs without creating an object array that would require pickle.
    ids = [int(node.get("external_id", node["id"])) for node in mesher.nodes]

    try:
        external_ids = np.asarray(ids, dtype=np.int64)
    except OverflowError:
        external_ids = np.asarray([str(node_id) for node_id in ids])

    # Save arrays in mesh row order. Keep the original tags and model settings needed to rebuild the
    # device.
    np.savez_compressed(
        filename,
        metadata_json=json.dumps({} if metadata is None else metadata, default=_json_number),
        model_revision=2,
        physics_json=json.dumps(asdict(config) if config is not None else None, default=_json_number),
        doping_profiles_json=json.dumps(mesher.doping_regions, default=_json_number),
        points_um=[(node["x"], node["y"]) for node in mesher.nodes],
        external_node_ids=external_ids,
        triangles=[element["nodes"] for element in mesher.elements],
        triangle_regions=[element["region_id"] for element in mesher.elements],
        triangle_donors_cm3=[element["donor_concentration"] for element in mesher.elements],
        triangle_acceptors_cm3=[element["acceptor_concentration"] for element in mesher.elements],
        region_ids=[region["id"] for region in mesher.regions],
        region_names=[region["name"] for region in mesher.regions],
        region_materials=[region["material"] for region in mesher.regions],
        region_colors=[region["color"] for region in mesher.regions],
        contact_edges=np.asarray(contact_edges, dtype=int).reshape(-1, 2),
        edge_contacts=edge_contacts, contact_names=contacts,
        contact_types=[contact["type"] for contact in mesher.contacts],
        contact_options_json=json.dumps([{key: contact[key] for key in ("barrier_height", "v_surf_n", "v_surf_p")
                                          if contact.get(key) is not None} for contact in mesher.contacts]),
        contact_default_voltages_v=[contact["voltage"] for contact in mesher.contacts],
        contact_offsets_v=[contact.get("potential_offset", 0) for contact in mesher.contacts],
        contact_work_functions_ev=[np.nan if contact["work_function"] is None else contact["work_function"]
                                   for contact in mesher.contacts],
        sweep_voltages_v=[point["voltage"] for point in results],
        applied_voltages_v=[[state.applied_voltages[name] for name in contacts] for state in states],
        requested_points=[point["requested"] for point in results],
        solver_names=[point.get("solver", "") for point in results],
        iteration_counts=[point.get("iterations", 0) for point in results],
        residuals=[[point.get(key, np.nan) for key in ("charge_residual", "electron_residual", "hole_residual")]
                   for point in results],
        terminal_currents_a_per_cm=[[point["terminal_currents"][name] for name in contacts] for point in results],
        terminal_charges_c_per_cm=[[point["terminal_charge"][name] for name in contacts] for point in results],
        potential_v=[state.potential for state in states],
        electrons_cm3=[state.n for state in states], holes_cm3=[state.p for state in states],
    )


def save_iv_csv(filename, results, sweep_contact, current_contact, current_units="A/um"):
    """Export a two-column terminal curve for direct comparison with reference runs."""

    # Convert only the two-column display export. The detailed sweep file stores A/cm.
    scale = current_depth_factor(current_units)

    with open(filename, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow((f"{sweep_contact.title()} voltage (V)", f"{current_contact.title()} current ({current_units})"))

        for point in results:
            writer.writerow((point["voltage"], scale * point["terminal_currents"][current_contact]))


def _saved_array(data, name, shape):
    values = data[name]

    if values.shape != shape:
        raise ValueError(f"Archive field '{name}' has shape {values.shape}. Expected {shape}.")

    return values


def load_simulation(filename, physics_config=None):
    """Reload a saved triangular mesh and sweep without running the solver."""

    from Meshing_FVM.Device_Mesher import DeviceMesher
    from Physics.models_config import PhysicsConfig
    from Physics.physics_engine import PhysicsEngine
    from Solver_FVM.Boundaries.Boundary_Manager import BoundaryManager
    from Solver_FVM.Device_State import DeviceState

    with np.load(filename, allow_pickle=False) as data:
        # Rebuild only mesh data. File connectivity uses point-row indices.
        mesher = DeviceMesher()
        names = data["region_names"] if "region_names" in data else data["region_materials"]
        colors = data["region_colors"] if "region_colors" in data else ["lightgrey"] * len(names)

        for region_id, name, material, color in zip(data["region_ids"], names, data["region_materials"], colors):
            mesher.add_device_region(str(name), str(material), region_id=int(region_id), color=str(color))

        # Register the terminal definitions before locating their tagged edges.
        contact_names = data["contact_names"].tolist()
        contact_shape = (len(contact_names),)
        kinds = _saved_array(data, "contact_types", contact_shape)
        offsets = _saved_array(data, "contact_offsets_v", contact_shape) if "contact_offsets_v" in data else np.zeros(contact_shape)
        work_functions = (_saved_array(data, "contact_work_functions_ev", contact_shape)
                          if "contact_work_functions_ev" in data else np.full(contact_shape, np.nan))
        defaults = (_saved_array(data, "contact_default_voltages_v", contact_shape)
                    if "contact_default_voltages_v" in data else np.zeros(contact_shape))

        contact_options = (json.loads(str(data["contact_options_json"])) if "contact_options_json" in data
                           else [{} for name in contact_names])
        for name, kind, offset, work_function, default_voltage, options in zip(
                contact_names, kinds, offsets, work_functions, defaults, contact_options, strict=True):
            if kind == "GATE" and "model_revision" not in data:
                work_function = np.nan  # Historical gates used only the stored voltage offset.
            mesher.add_contact(name, contact_type=str(kind), potential_offset=float(offset),
                               work_function=None if np.isnan(work_function) else float(work_function), **options)
            mesher.set_contact_voltage(name, float(default_voltage))

        # Reject invalid row indices before NumPy can wrap a negative index to the end of the mesh.
        points = data["points_um"]
        triangles = data["triangles"]
        edges = data["contact_edges"]

        for name, rows, width in (("triangles", triangles, 3), ("contact_edges", edges, 2)):
            if (rows.ndim != 2 or rows.shape[1] != width or not np.issubdtype(rows.dtype, np.integer)
                    or np.any(rows < 0) or np.any(rows >= len(points))):
                raise ValueError(f"Archive field '{name}' must use valid point-row indices.")

        contact_edges = {name: [] for name in contact_names}

        for name, edge in zip(_saved_array(data, "edge_contacts", (len(edges),)), edges):
            contact_edges[str(name)].append(edge)

        # Convert dense archive rows back into the external IDs expected by the tagged mesh loader.
        external = (_saved_array(data, "external_node_ids", (len(points),))
                    if "external_node_ids" in data else np.arange(len(points)))

        if external.dtype.kind in "SU":
            external = np.array([int(value) for value in external], dtype=object)
        elif external.dtype.kind not in "iu":
            raise ValueError("Archive node IDs must be integers.")

        tagged_contacts = {name: external[np.asarray(edges, dtype=int)] for name, edges in contact_edges.items()}

        mesher.load_triangular_mesh(points, external[triangles], data["triangle_regions"],
                                    tagged_contacts, node_ids=external)

        # Recover the nodal doping integrals from the element concentrations used in the saved run.
        element_doping = np.column_stack([_saved_array(data, key, (len(triangles),))
                                         for key in ("triangle_donors_cm3", "triangle_acceptors_cm3")])
        mesher._calculate_doping_integrals(element_doping)

        if "doping_profiles_json" in data:
            mesher.doping_regions = json.loads(str(data["doping_profiles_json"]))

        # Older archives can still reload their fields. A supplied model also
        # enables band and current-density plots when they lack saved settings.
        saved_config = json.loads(str(data["physics_json"])) if "physics_json" in data else None
        physics_issue = None

        if physics_config is None and saved_config is not None:
            legacy = "model_revision" not in data
            if legacy and saved_config.get("linear_impact_ionization"):
                physics_issue = "This archive used a historical impact ionization model."
            elif (legacy and saved_config.get("temperature", 300) != 300
                  and (saved_config.get("Eg_Passler_model_temperature_dependence")
                       or not saved_config.get("doping_dependent_mobility"))):
                physics_issue = "This archive predates the correction to temperature-dependent material properties."
            else:
                saved_config.pop("impact_driving_field", None)
                if legacy and "SCHOTTKY" in kinds:
                    saved_config.update(electron_affinity=4.05, richardson_n=112.0, richardson_p=32.0)
                physics_config = PhysicsConfig(**saved_config)

        metadata = json.loads(str(data["metadata_json"])) if "metadata_json" in data else {}

        # Prepare the shared mesh, material settings and boundary manager before copying individual
        # operating points.
        template = DeviceState(mesher)
        template.physics_config = physics_config
        physics = None if physics_config is None else PhysicsEngine(physics_config)
        boundary_manager = None

        if physics is not None:
            template.bandgap_shift = physics.carrier_potential_shift(template)
            boundary_manager = BoundaryManager(mesher, physics.intrinsic_concentration, physics.temperature,
                                               density_of_states=physics.density_of_states,
                                               electron_affinity=physics_config.electron_affinity,
                                               richardson=(physics_config.richardson_n, physics_config.richardson_p))

        # Restore boundary targets as well as the raw arrays so a reloaded
        # operating point can be used for terminal calculations or continuation.
        voltages = data["sweep_voltages_v"]

        if voltages.ndim != 1 or not len(voltages):
            raise ValueError("The archive must contain at least one sweep voltage.")

        node_shape = (len(voltages), len(points))
        terminal_shape = (len(voltages), len(contact_names))
        potential, electrons, holes = (_saved_array(data, key, node_shape)
                                      for key in ("potential_v", "electrons_cm3", "holes_cm3"))
        biases = _saved_array(data, "applied_voltages_v", terminal_shape)
        requested = _saved_array(data, "requested_points", voltages.shape)
        currents = _saved_array(data, "terminal_currents_a_per_cm", terminal_shape)
        charges = _saved_array(data, "terminal_charges_c_per_cm", terminal_shape)

        if not all(np.all(np.isfinite(field)) for field in (voltages, potential, electrons, holes, biases, currents, charges)):
            raise ValueError("The archive contains non-finite bias, field or terminal values.")

        # Read convergence diagnostics when the archive includes them.
        solvers = data["solver_names"] if "solver_names" in data else [""] * len(biases)
        iterations = data["iteration_counts"] if "iteration_counts" in data else np.zeros(len(biases), dtype=int)
        residuals = data["residuals"] if "residuals" in data else np.full((len(biases), 3), np.nan)
        results = []

        for index, voltage in enumerate(voltages):
            state = template.copy_solution()
            state.applied_voltages = dict(zip(contact_names, biases[index]))

            if boundary_manager is not None:
                boundary_manager.apply_bias(state, state.applied_voltages)

            # Restore the solved arrays after applying the contact model so the operating point
            # matches the archive.
            state.potential[:], state.n[:], state.p[:] = potential[index], electrons[index], holes[index]

            results.append({
                "voltage": float(voltage), "state_data": state, "requested": bool(requested[index]),
                "solver": str(solvers[index]), "iterations": int(iterations[index]),
                "charge_residual": residuals[index, 0], "electron_residual": residuals[index, 1],
                "hole_residual": residuals[index, 2],
                "terminal_currents": dict(zip(contact_names, currents[index])),
                "terminal_charge": dict(zip(contact_names, charges[index])),
            })

    return {"mesher": mesher, "sweep_results": results, "physics_engine": physics, "metadata": metadata,
            "physics_issue": physics_issue}
