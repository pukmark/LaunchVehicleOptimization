"""Portable custom vehicle definitions and the units used by their editor."""
from copy import deepcopy
import math
import json
import os
from pathlib import Path
import tempfile


BUILTIN_VEHICLES = {"Falcon 9": 1, "Starship": 2, "Starship V3": 3, "New Glenn": 4,
                    "Falcon 9 True": 5, "Electron": 6}
TONNE_FORCE = 1000. * 9.80665
# Attribute, display label, display unit, conversion from display units to SI.
VEHICLE_PARAMETER_GROUPS = {
    "Geometry & mass": (
        ("Diameter", "Diameter", "m", 1.),
        ("EmptyFirstStageMass", "First-stage dry mass", "t", 1000.),
        ("EmptySecondStageMass", "Second-stage dry mass", "t", 1000.),
        ("FirstStagePropellentMass", "First-stage propellant mass", "t", 1000.),
        ("SecondStagePropellentMass", "Second-stage propellant mass", "t", 1000.),
        ("FairingMass", "Fairing mass", "t", 1000.),
    ),
    "Propulsion": (
        ("FirstStage_SL_Isp", "First-stage sea-level Isp", "s", 1.),
        ("FirstStage_Vac_Isp", "First-stage vacuum Isp", "s", 1.),
        ("FirstStage_SL_Thrust", "First-stage sea-level thrust", "tf", TONNE_FORCE),
        ("FirstStage_Vac_Thrust", "First-stage vacuum thrust", "tf", TONNE_FORCE),
        ("FirstStage_MinThrust_Factor", "First-stage minimum throttle", "fraction", 1.),
        ("FirstStage_MaxThrust_Factor", "First-stage maximum throttle", "fraction", 1.),
        ("FirstStage_MinThrust_IspFactor", "First-stage Isp at minimum throttle", "fraction", 1.),
        ("FirstStage_Ae", "First-stage total nozzle exit area", "m²", 1.),
        ("SecondStage_Thrust", "Second-stage thrust", "tf", TONNE_FORCE),
        ("SecondStage_Vac_Isp", "Second-stage vacuum Isp", "s", 1.),
        ("SecondStage_MinThrust_Factor", "Second-stage minimum throttle", "fraction", 1.),
        ("SecondStage_MaxThrust_Factor", "Second-stage maximum throttle", "fraction", 1.),
        ("SecondStage_MinThrust_IspFactor", "Second-stage Isp at minimum throttle", "fraction", 1.),
    ),
    "Impulsive kick maneuver": (
        ("KickDryMass", "Kick hardware dry mass", "t", 1000.),
        ("KickPropellantMass", "Kick propellant mass", "t", 1000.),
        ("KickVacIsp", "Kick vacuum Isp", "s", 1.),
    ),
    "Ascent aerodynamics": (
        ("FirstStage_CLa", "First-stage lift slope", "1/rad", 1.),
        ("FirstStage_Cd0", "First-stage base drag coefficient", "dimensionless", 1.),
        ("FirstStage_Cda2", "First-stage drag angle coefficient", "1/rad²", 1.),
        ("FirstStage_MaxAlpha", "Maximum angle of attack", "deg", math.pi / 180.),
        ("FairingSeparationAltitude", "Fairing separation altitude", "km", 1000.),
        ("FirstStage_MaxDynamicPressure", "Maximum ascent dynamic pressure", "kPa", 1000.),
        ("FirstStage_StageSeparationMaxDynamicPressure", "Maximum separation dynamic pressure", "kPa", 1000.),
        ("FirstStage_MaxQdynAlpha", "Maximum dynamic pressure × angle", "kPa·rad", 1000.),
    ),
    "Booster recovery": (
        ("Booster_Cd0", "Booster base drag coefficient", "dimensionless", 1.),
        ("Booster_MaxDynamicPressure", "Maximum return dynamic pressure", "kPa", 1000.),
        ("Booster_MaxHeatFlux", "Maximum return heat flux", "kW/m²", 1000.),
        ("Booster_k_empirical", "Empirical heat-flux coefficient", "model units", 1.),
    ),
    "Flight limits": (
        ("SecondStage_CoastTimeAfterSep", "Coast after stage separation", "s", 1.),
        ("Payload_Max_acc", "Maximum payload acceleration", "m/s²", 1.),
        ("ParkingOrbit_PerigeeAlt", "Minimum parking-orbit perigee", "km", 1000.),
    ),
}
VEHICLE_PARAMETERS = {item[0]: item for group in VEHICLE_PARAMETER_GROUPS.values() for item in group}
NONNEGATIVE_PARAMETERS = {
    "FairingMass", "FirstStage_Ae", "FirstStage_CLa", "FirstStage_Cd0", "FirstStage_Cda2",
    "FairingSeparationAltitude", "Booster_Cd0",
    "Booster_k_empirical", "SecondStage_CoastTimeAfterSep",
    "KickDryMass", "KickPropellantMass", "KickVacIsp",
}
KICK_PARAMETERS = ('KickDryMass', 'KickPropellantMass', 'KickVacIsp')
LEGACY_KICK_PARAMETERS = {'ThirdStage_EmptyMass': 'KickDryMass',
                          'ThirdStage_PropellentMass': 'KickPropellantMass',
                          'ThirdStage_Vac_Isp': 'KickVacIsp'}


def validate_vehicle_definition(definition):
    """Return a fresh definition in SI, rejecting missing or unsafe parameters."""
    if not isinstance(definition, dict) or set(definition) != {"name", "parameters"}:
        raise ValueError("A custom vehicle needs a name and its complete parameter set.")
    name = definition['name']
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80:
        raise ValueError("Vehicle name must contain 1–80 characters.")
    name = name.strip()
    if any(ord(character) < 32 for character in name):
        raise ValueError("Vehicle name cannot contain control characters.")
    supplied = definition['parameters']
    # Older files included two unused booster coefficients removed from the model.
    if isinstance(supplied, dict):
        retired = ('Booster_Cda2', 'Booster_CLa', 'ThirdStage_Thrust',
                   'ThirdStage_MinThrust_Factor', 'ThirdStage_MinThrust_IspFactor',
                   'ThirdStage_CoastTimeAfterSep')
        supplied = {key: value for key, value in supplied.items() if key not in retired}
        for old, new in LEGACY_KICK_PARAMETERS.items():
            if old in supplied:
                if new not in supplied:
                    supplied[new] = supplied[old]
                supplied.pop(old)
        if not any(key in supplied for key in KICK_PARAMETERS):
            supplied.update({key: 0. for key in KICK_PARAMETERS})
        supplied.setdefault('FirstStage_MaxThrust_Factor', 1.0)
        supplied.setdefault('SecondStage_MaxThrust_Factor', 1.0)
    if not isinstance(supplied, dict) or set(supplied) != set(VEHICLE_PARAMETERS):
        raise ValueError("Custom vehicle parameters must contain exactly all fields shown in the editor.")
    parameters = {}
    for key, (_, label, _, _) in VEHICLE_PARAMETERS.items():
        try:
            if isinstance(supplied[key], bool):
                raise ValueError
            value = float(supplied[key])
        except (TypeError, ValueError):
            raise ValueError(f"{label}: enter a number.") from None
        if not math.isfinite(value):
            raise ValueError(f"{label}: enter a finite number.")
        if value < 0 or value == 0 and key not in NONNEGATIVE_PARAMETERS:
            raise ValueError(f"{label}: must be {'nonnegative' if key in NONNEGATIVE_PARAMETERS else 'positive'}.")
        if key.endswith(('MinThrust_Factor', 'MaxThrust_Factor', 'MinThrust_IspFactor')) and value > 1:
            raise ValueError(f"{label}: must be between 0 and 1.")
        if key == 'FirstStage_MaxAlpha' and value > math.pi / 2:
            raise ValueError("Maximum angle of attack cannot exceed 90 degrees.")
        parameters[key] = value
    for stage in ('FirstStage', 'SecondStage'):
        if parameters[f'{stage}_MinThrust_Factor'] > parameters[f'{stage}_MaxThrust_Factor']:
            raise ValueError(f'{stage}: minimum throttle cannot exceed maximum throttle.')
    enabled = parameters['KickPropellantMass'] > 0.
    required = ('KickDryMass', 'KickVacIsp')
    if enabled and any(parameters[name] <= 0. for name in required):
        raise ValueError('An enabled kick maneuver requires positive dry mass and Isp.')
    if not enabled and any(parameters[name] != 0. for name in KICK_PARAMETERS):
        raise ValueError('Set all kick-maneuver fields to zero when kick propellant mass is zero.')
    return {'name': name, 'parameters': parameters}


def allowed_recoveries(configuration):
    """Return recovery strategies supported by a built-in or custom vehicle."""
    return ('EXP',) if configuration == BUILTIN_VEHICLES['Electron'] else ('EXP', 'ASDS', 'RTLS')


def vehicle_editor_values(configuration):
    """Copy the selected nominal model into the editor's display units."""
    from LV_Type_scaled import VLType
    model = VLType()
    model.ApplyVehicleConfiguration(configuration)
    return {name: repr(float(getattr(model, name)) / spec[3]) for name, spec in VEHICLE_PARAMETERS.items()}


def vehicle_from_editor(name, values):
    if set(values) != set(VEHICLE_PARAMETERS):
        raise ValueError("Fill in every vehicle parameter.")
    parameters = {}
    for key, (_, label, _, scale) in VEHICLE_PARAMETERS.items():
        try:
            parameters[key] = float(values[key]) * scale
        except (TypeError, ValueError):
            raise ValueError(f"{label}: enter a number.") from None
    return validate_vehicle_definition({'name': name, 'parameters': parameters})


def vehicle_catalog(definitions=()):
    """Validate the saved library without changing built-in configurations."""
    if not isinstance(definitions, (list, tuple)):
        raise ValueError("Custom vehicles must be a list.")
    catalog = dict(BUILTIN_VEHICLES)
    names = {name.casefold() for name in catalog}
    for definition in definitions:
        definition = validate_vehicle_definition(definition)
        name = definition['name']
        if name.casefold() in names:
            raise ValueError(f"A vehicle named {name!r} already exists.")
        names.add(name.casefold())
        catalog[name] = definition
    return catalog


def migrate_builtin_vehicles(state):
    """Promote identical saved definitions; preserve older variants under new names.

    Historical solver requests and results keep their original parameter snapshots.
    Only the editable library and case inputs are migrated.
    """
    state = deepcopy(state)
    definitions = state.get('custom_vehicles', [])
    if not isinstance(definitions, (list, tuple)):
        raise ValueError("Custom vehicles must be a list.")
    definitions = [validate_vehicle_definition(value) for value in definitions]
    original_parameters = {value['name']: value['parameters'] for value in definitions}
    reserved = {name.casefold() for name in BUILTIN_VEHICLES}
    reserved.update(value['name'].casefold() for value in definitions)
    canonical = {name.casefold(): name for name in BUILTIN_VEHICLES}
    migrated, replacements = [], {}
    for definition in definitions:
        old_name = definition['name']
        builtin = canonical.get(old_name.casefold())
        if builtin is None:
            migrated.append(definition)
            continue
        from LV_Type_scaled import VLType
        model = VLType()
        model.ApplyVehicleConfiguration(BUILTIN_VEHICLES[builtin])
        matches = all(math.isclose(value, getattr(model, name), rel_tol=1e-12, abs_tol=1e-12)
                      for name, value in definition['parameters'].items())
        if matches:
            replacements[old_name] = (builtin, None)
        else:
            number = 1
            while True:
                suffix = ' (custom)' if number == 1 else f' (custom {number})'
                name = old_name[:80 - len(suffix)] + suffix
                if name.casefold() not in reserved:
                    break
                number += 1
            reserved.add(name.casefold())
            definition['name'] = name
            migrated.append(definition)
            replacements[old_name] = (name, definition)
    state['custom_vehicles'] = migrated
    for case in state.get('cases', []):
        for key in ('draft', 'computed_inputs'):
            inputs = case.get(key)
            if not inputs or inputs.get('vehicle') not in replacements:
                continue
            name, definition = replacements[inputs['vehicle']]
            if key == 'computed_inputs':
                # Retain a historical definition if it differs from the library.
                original = inputs.get('vehicle_definition')
                if original and original['parameters'] != original_parameters[inputs['vehicle']]:
                    continue
            inputs['vehicle'] = name
            if definition is None:
                inputs.pop('vehicle_definition', None)
            else:
                inputs['vehicle_definition'] = deepcopy(definition)
    return state


def vehicle_name(configuration):
    if isinstance(configuration, dict):
        return configuration['name']
    return next(name for name, number in BUILTIN_VEHICLES.items() if number == configuration)


def read_vehicle_definition(path):
    """Read a standalone vehicle file and validate its complete SI parameters."""
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if (not isinstance(payload, dict) or payload.get('format') != 'launch-vehicle-configuration'
            or type(payload.get('version')) is not int or payload['version'] != 1):
        raise ValueError('Unrecognized launch vehicle configuration format.')
    return validate_vehicle_definition(payload.get('vehicle'))


def write_vehicle_definition(path, definition):
    """Atomically export a validated vehicle, independently of GUI sessions."""
    definition = validate_vehicle_definition(definition)
    payload = json.dumps({'format': 'launch-vehicle-configuration', 'version': 1,
                          'vehicle': definition}, ensure_ascii=False, indent=2, allow_nan=False)
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.vehicle_', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
