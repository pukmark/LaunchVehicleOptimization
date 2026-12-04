# Detailed usage guide

See the [README](../README.md) for installation and a first run. All commands
below assume you are in the repository root with `.venv` activated.

## Cases, targets, and payload sensitivities

Click **Export data CSV…** beside the flight simulation title to choose any
combination of completed cases and loaded telemetry, then choose **Save CSV…**.
Export selection is independent of the plot Display checkboxes and uses the
last computed results for each case. The first column, `time_since_launch_s`,
is launch-relative time in seconds; remaining columns identify the case,
flight phase, measurement, and units. The file includes altitude, velocity
components and speed, mass, specific acceleration, speed acceleration, Qdyn,
controls, Isp, and orbital histories where available, including booster
return and reconstructed second-stage coast. Derived quantities have separate
columns. Illustrated second burns are labelled and use their calculated
physical start time rather than the plot's illustrative offset.

Second-stage time histories include `inclination_deg`, `perigee_altitude_km`,
and `apogee_altitude_km`, alongside inclination in radians and geocentric apsis
radii in metres. Saved orbital histories use their original solver samples;
reconstructed coast and illustrated second-burn elements are derived from their
ECI states. Derived apogee is blank for unbound trajectories. Negative apsis
altitudes are preserved during ascent.

The CSV starts with a parameter block listing each selected case's constants once:
computed payload mass (kg), launch vehicle name, launch site name/latitude/
longitude/altitude, and target orbit name/apogee/perigee/inclination. Orbit
altitudes use km, radii use m, and angles use degrees. These values come from
the saved result and run request, so subsequent form edits do not change them.
`non_nominal_dispersions_json` lists the dispersion settings that differ from
`DispesrionFactorsType` defaults; each changed setting also has a separate
`dispersion.` parameter in its original model units. `{}` means all
saved dispersions are nominal; unavailable metadata stays blank.
The case summary displays the saved optimized `LaunchAz` converted from radians
to degrees. CSV parameter rows include `launch_azimuth_rad`,
`launch_azimuth_deg`, `payload_mass_kg`, and
`second_stage_propellant_remaining_kg`. The residual uses the saved vehicle and
dispersions and subtracts stage-two dry mass, payload, and the reserved final
burn propellant from the final stage-two mass, matching the GUI estimate.

Parameter rows begin with `#` and have case, parameter, and value fields.
A blank line separates them from the time-series header and data; constants
are not repeated as time-series columns. To load just the time data in pandas,
use `pd.read_csv(path, comment='#')`.

Samples retain their original timestamps, including repeated phase-boundary
times. Different sample grids share one sorted time column without interpolation;
missing values and terminal controls remain blank. Telemetry includes its
original loaded columns and recognized/derived channels, with the current time
shift applied to the first column. Original telemetry time columns retain their
source values.

The GUI starts with nominal `DispesrionFactorsType` defaults, Falcon 9,
expendable flight, and a 200 × 200 km LEO target at 28.6° inclination, maximizing
payload. The **Target orbit** fields let you edit apogee and perigee altitudes
in km above Earth’s reference radius, and inclination in degrees (0–180).
Apogee must be at least perigee, and both altitudes must be positive. Edit these
or any dispersion value in the right panel, then click **Run Case 1** at
the bottom right. The selected orbit is saved with the run and used in the
result plots. Multipliers are marked `×`; mass and
altitude offsets use kg and m, and stage partition is a fractional offset.
**Reset dispersion to defaults** restores the nominal factors.
The **Sensitivity** tab has a dedicated **Run payload sensitivities** button.
**Run sensitivities** reuses a successful matching maximum-payload nominal result
with sensitivity data. If that result is unavailable, the GUI asks permission
to run the required nominal scenario and then calculate sensitivities. Declining
starts no work; approving retains the case's existing trajectory results.
If the selected recovery strategies differ from the nominal run, the same
confirmation allows a nominal solve for each selected strategy, followed by
its analytic sensitivities.
Choose the vehicle, recovery strategy, target orbit, launch site, and baseline
dispersion in the right panel. The sweep always maximizes payload, independently
of the fixed-payload entry, and holds the other settings fixed while changing
one parameter at a time. Dispersion fields and five physical launch limits are selected by default;
**Parameters / steps…** lets you select a subset and edit the positive step sizes.
Default steps are 1% of current multipliers or physical stage masses, 100 m for
launch altitude, and 0.001 for stage partition. Mass steps remain meaningful
when the baseline dispersion offsets are zero. Stage partition retains the
model's coupled dry-mass/propellant changes.

The additional limits are `FirstStage_MaxDynamicPressure` (ascent),
`Booster_MaxDynamicPressure` (recovery),
`FirstStage_StageSeparationMaxDynamicPressure`, `FairingSeparationAltitude`, and
`Payload_Max_acc`. Their default steps are 1% of the selected vehicle's values.
Pressure values and steps use Pa, fairing altitude uses m, and acceleration uses
m/s². These changes leave the other vehicle parameters and dispersion factors
fixed. Recovery pressure has no effect on expendable trajectories.

In **Parameters / steps…**, select one or more **Recovery strategies** (EXP,
ASDS, RTLS). The program loops over the selected strategies, optimizing a fresh
baseline for each. Each table row and chart bar identifies its strategy; the
summary shows their separate baseline payloads. Strategy selections are saved
with the case. A failed strategy does not prevent the remaining strategies
from running, and cancellation preserves completed results.

The sweep re-solves the baseline and both ±step cases (`1 + 2 × parameters`
solves per selected recovery strategy). Each baseline starts from the built-in
initial guess. Every perturbed trajectory starts from a fresh copy of that
optimized baseline.
The table shows both maximum payloads, the central derivative
`dP/dp = (P+ - P-) / (2 step)` in kg per parameter unit, and estimated payload
change in kg and percent for a positive step. The chart ranks those signed
changes; its ranking depends on the configured steps. These are local numerical
estimates: compare a second step size to check solver noise and nonlinear effects.
Failed solves show their status and contribute no derivative. The GUI stays
responsive, displays progress, and supports **Cancel** with partial results.
Each case retains its own sensitivity settings and report in saved GUI states;
editing its inputs marks the displayed report as using its saved baseline.
Reports persist in GUI state; worker files and logs use temporary job storage.

Use **Export results CSV…** in the Sensitivity tab to save the selected case's
report. The CSV contains a baseline row for each attempted recovery strategy
and a row for every computed parameter, including failed or cancelled rows.
Values retain their full numerical precision. Columns include units, orbit
radii and altitudes, inclination, launch coordinates, nominal dispersion,
nominal and dispersed vehicle parameters in SI, payloads, and error messages.
Export uses the saved analysis inputs, even if the form has since changed.

For new analyses, the first CSV data row's `report_json` cell also contains the
complete report: requests, selected steps and strategies, run-time vehicle
snapshots, initial and optimized-baseline warm starts, package versions, solver
environment, and source-file SHA-256 hashes. Preserve the corresponding source
version to reproduce its numerical model. Trajectory arrays are JSON lists;
convert state/control/time fields back to NumPy arrays when reusing a saved
warm start with the Python optimizer. Later rows leave `report_json` empty.
Older saved reports can still be exported, but the CSV explicitly marks missing
historical vehicle and solver snapshots; rerun the analysis to capture them.

Python callers can use `compute_sensitivities(request, steps,
recoveries=['ASDS', 'RTLS'])` from `PayloadSensitivity.py`. Step sizes use SI
units for physical limits. A multi-strategy report includes individual `runs`
and a combined `rows` list carrying each row's `recovery` strategy.

## Vehicle definitions and 3D trajectories

Each dispersion name shows its nominal vehicle quantity in the main panel and
fit dialog: Isp in seconds (`s`), thrust in metric ton-force (`tf`), and mass in
metric tons (`t`). First-stage propulsion shows both sea-level (SL) and vacuum
values. These annotations follow the selected vehicle and launch-site altitude;
the editable factors and mass offsets retain their existing units.

Click **New vehicle…** beside the vehicle selector to create a vehicle from the
currently selected vehicle's nominal parameters. The editor includes geometry,
dry/propellant/fairing masses, sea-level and vacuum propulsion, aerodynamic
coefficients and limits, booster recovery loads, and flight limits. Enter masses
in metric tons, thrust in metric ton-force, and Isp in seconds. Give the vehicle
a unique name and click **Create vehicle** to add it to the selector and select
it for the active case. Existing cases retain their own vehicle selections.
Custom vehicles can also be used as templates for another new vehicle.

The plots use most of the available height. Scenario summaries are collapsed
by default; click **Show scenario details** above the graphs to open a compact,
scrollable summary, and **Hide scenario details** to reclaim that space. Case
selection, display controls, and a single-line status remain visible.
The **Solver output** tab sits beside **Fit results** and contains the live
solver log, leaving the full notebook height available for graphs.

The **Edit…**, **Save…**, and **Load…** buttons appear alongside **New vehicle…**
below the vehicle selector. **Edit…** opens the selected custom configuration;
click **Apply changes** to update it, including any cases that select it. You
can rename it in the same editor. Previous computed results remain visible and
are marked as edited until those cases are recomputed. Editing a built-in
vehicle opens a new custom copy instead.

**Save…** exports the selected vehicle's nominal parameters to a standalone
JSON file, with values stored in SI units. **Load…** validates that file, adds
the vehicle to the library, and selects it for the active case. An identical
existing custom configuration is selected again; a conflicting name receives
a numbered suffix so existing configurations are preserved. These files contain
only the vehicle definition. Use **Save state…** and **Load state…** to transfer
complete sessions with case settings and results.

The **Paper figures** tab compares all cases with **Display** enabled against
the displayed telemetry. It shows altitude [km], Earth-fixed velocity [m/s], and
its signed speed derivative [m/s²] versus mission time in three plots spanning first stage, second stage (including
the separation coast), and booster return. Case colors, telemetry column assignment,
and the telemetry time shift follow the main controls. One shared legend lists
each case and telemetry once; points distinguish telemetry from simulation lines.
The acceleration plot uses backward differences of ECEF speed for both sources,
including gravity, rather than supplied accelerometer values. Each simulation
segment is differentiated separately; missing telemetry samples remain gaps.
**Export paper figure…** saves a fixed 7.2 × 6 inch figure as vector PDF or SVG,
or as a 600 dpi PNG, independently of the GUI window size. A separate readout below the graphs lists
both robust and squared costs for every displayed case. These costs use the
plotted altitude/velocity telemetry and current time shift, normalized by 1000 m
and 25 m/s respectively, with equal phase/channel weights. Only finite overlapping
samples contribute; the compared/observed sample count exposes missing coverage.
These are measurement comparison costs, without the fitting search's automatic
synchronization, acceleration/pressure, timing, or parameter-change penalties.
The cost readout is excluded from exported figures.

The **3D trajectory** tab shows first- and second-stage ascent in ECI coordinates,
Earth, the equatorial plane, and parking/final orbits, with XY, YZ, and XZ
projections as in `Main.py`. Drag the 3D view to rotate it and use the plot
toolbar to save the figure. Case colors and **Display** selections also apply
to this tab. Orbit shapes are sampled as two-body ellipses; the final orbit
uses the saved target speed and the smallest plane rotation that reaches the
target inclination at parking apogee, allowing final RAAN to vary as in the
optimizer. Apogee need not lie on the equator. A star marks the final burn in
the 3D view and each projection. Circular parking orbits use an equatorial
node. Geometrically unreachable target inclinations show an explanation;
matching parking and target inclinations produce a speed-only burn.
Unbound states show the ascent
with an explanation instead of an orbit. Scalar altitude/speed telemetry has
no 3D position information and is shown on its existing flight-phase tabs.
The first-stage path uses the saved launch-site/azimuth transform, matching the
solver's stage-separation frame. Each displayed case has its own results box
with matching text and border colors: payload, launch azimuth (east from north),
parking-to-final-orbit Δv, orbit apogee/perigee, parking and final
inclinations, inclination change, actual plane rotation, MECO
and SECO mission times, maximum ascent dynamic pressure, and orbit-burn propellant.
The case summary also shows the maneuver's Δv, inclination change, and plane rotation.

Vehicle definitions are saved with the GUI state and included in optimization
and telemetry-fit requests and results. The editor's **Context** tab shows the
fixed Earth environment and explains which quantities are calculated. Launch
site, target orbit, payload, and dispersion remain case settings; the existing
flight equations and recovery engine fractions also apply to custom vehicles.

## Launch sites and case comparison

**Launch site** is saved independently for each case. Presets include Kennedy
Space Center (the original nominal location), Vandenberg, Starbase (Boca Chica),
Kourou, Equator, and North Pole. Select **Custom** or edit any coordinate to enter
latitude (degrees north), longitude (degrees east; west is negative), and altitude
(metres). Editing a coordinate switches the preset to Custom. Effective launch
altitude is the site altitude plus `LaunchAltDelta`. Coordinates feed all flight
models and the local/ECEF telemetry comparisons; computed curves retain their
original site until that case is recomputed. Target orbit inclination is edited
separately, including 0° equatorial and 90° polar targets.

Presets are approximate regional coordinates with zero default altitude, not
surveyed pad elevations. Kennedy retains 28.6° N, 80.6° W for compatibility;
Vandenberg and Kourou follow [NASA/JPL launch-site references, table 6-1](https://descanso.jpl.nasa.gov/monograph/series12/LunarTraj--Overall.pdf).
Starbase uses the [USACE Boca Chica facility location](https://www.swg.usace.army.mil/Portals/26/docs/regulatory/PN%20APRIL/PN2_201200381.pdf?ver=mYDsA57a8HMJK0MxAGcVxg%3D%3D).
Equator (0°, 0°) and North Pole (90°, 0°) are idealized reference sites; longitude
at the pole defines the local heading convention. Site selection supplies launch
geometry; geographic flight corridors are not modeled. Old saved cases load at
Kennedy; **Reset GUI** also restores Kennedy for all four cases.

**Payload mass [kg]** is saved independently for each case. Enter a positive
value to fix the payload mass, or zero/any negative value to maximize payload
(the default is `-1`). The computed case summary indicates whether its payload
was fixed or maximized.

Saved sessions from the three-case GUI remain compatible; Case 4 starts unused.

Use the four case slots above the plots to compare runs. Select a case to
edit its own vehicle, recovery, orbit, and dispersion settings; switching cases
preserves even unfinished edits. Click **Run Case N** or **Recompute Case N**
to solve the selected case. Each case has a distinct color (click **Color** to
change it) and a **Display** checkbox. All displayed, computed cases share the
same axes and legends in each flight-phase tab. Booster plots include only
cases with recovery results.

## Saving and restoring sessions

The GUI automatically saves all four case setups (including unfinished edits),
latest completed results, case colors and visibility, selected case and plot tab,
telemetry CSV path/color/display/column selection/time shift, and window layout.
Settings are saved after edits and when the window closes, then restored on the
next launch from `Results/gui/gui_state.json`. Telemetry is reloaded from its CSV;
if that file has moved, select it again with **Load telemetry CSV…**. Closing during
optimization cancels the active solve and retains the previous completed result;
reopening never starts an optimization automatically.

Use **Save state…** to export the same complete snapshot to a chosen JSON file,
and **Load state…** to restore it later. Loading a state file also updates the
automatic startup snapshot. A corrupt or incompatible file leaves the current
GUI state unchanged.

**Reset GUI** restores all four cases and display settings to their defaults and
clears the current plots and telemetry selection. The reset is saved immediately.
Previously saved optimization run folders remain on disk. **Reset dispersion to
defaults** still resets only the selected case's dispersion factors.

## Fitting dispersion to telemetry

Click **Fit dispersion to telemetry…** to search for factors that improve the
altitude, ECEF speed, acceleration, and dynamic-pressure comparison. The dialog
selects which factors to vary, absolute lower/upper bounds, solver-evaluation
budget (100 by default in the GUI), four error scales, and the destination case.
The initial factor selection is defined by `DEFAULT_PARAMETERS` in `DispersionFit.py`.
The default destination is an empty
comparison slot, so the source case remains available alongside the fit.
Each time the dialog opens, lower and upper bounds reset to the vehicle's nominal
defaults. The initial dispersion guess uses the selected case's current values;
its computed trajectory, when available, supplies the solver's initial guess.
Bounds can be edited for that search and must contain the initial values.

Every successful candidate is synchronized independently **before comparison**:
the first simulated stage-one speed is matched to the first rising interpolated
telemetry crossing. Stage-two speed is used if first-stage speed is unavailable.
Shifts are always recalculated from original telemetry times. A candidate that
cannot be synchronized is rejected. The existing manual telemetry shift does
not override this automatic per-candidate synchronization.

The search holds payload fixed. A positive payload entry is used directly;
maximize mode uses the source case's computed payload, or runs a preliminary
nominal optimization to determine it. It then uses bounded Powell search,
normalized errors balanced across available channels and phases,
and a configurable penalty for changes from the starting factors. The fitting
dialog's **Cost function** selects `robust` (default), `2(√(1+r²)−1)`, or
`squared`, `r²`, where `r = error / scale`. This choice applies to measurement
and phase timing errors and is saved with the case and fit report. Python callers
can pass `loss='squared'` to `fit_dispersion_to_telemetry()` or `score_candidate()`. Comparison
samples are fixed from baseline overlap (with a small boundary margin). First-
and second-stage comparisons use only times with positive telemetry acceleration
(`dv/dt > 0`, backward differences of ECEF speed). The same time mask applies to
all ascent channels; zero/negative acceleration and missing speed intervals
are excluded. This omits cutoff and coast samples before
second-stage ignition. Each stage needs speed telemetry to select its samples.
For **ASDS and RTLS**, available booster altitude and speed telemetry after
separation also contribute to the score, covering the return trajectory through
landing (including RTLS boostback). Booster samples include coasting and
deceleration; either altitude or speed can be used independently. **EXP** excludes
booster telemetry. All phases use the same per-candidate synchronization, which
still requires first- or second-stage speed telemetry. Booster errors receive the
same phase weighting as each ascent stage and appear in the fit report.
Missing coverage is penalized; below 90% coverage in any channel the candidate is rejected.
Rows with no usable telemetry measurement are skipped, including internal gaps;
they add neither a measurement residual nor a missing-coverage penalty. Missing
coverage means the simulation cannot predict an existing telemetry measurement.
Each fitted phase also receives a duration penalty in either direction and an
extra penalty for simulation samples later than that phase's last telemetry
reading. Timing uses the full first-to-last observed phase extent, including
coasts and cutoff samples, rather than the trimmed positive-acceleration fit
window. Empty leading/trailing rows do not extend a phase. These telemetry
bounds are fixed before searching. When unlabelled primary columns are shared
by first-stage ascent and booster return, the baseline separation time divides
them; explicitly labelled phase columns retain their complete observed extent.
**Phase timing error scale [s]** defaults to **5**; smaller values strengthen
both timing penalties. The fit report shows telemetry and simulation durations,
their difference, late sample counts, and end overruns for each fitted phase.
Acceleration and dynamic pressure contribute during **first- and second-stage
ascent only**, with the same selected loss as altitude and speed. These channels
are ignored for booster return and other phases, whether measured or calculated.
Finite supplied ascent telemetry takes precedence, with missing
values calculated where possible. Supplied acceleration follows the CSV's
specific-acceleration convention and is compared to the simulation's
non-gravitational force per unit mass (including aerodynamic forces).
Calculated acceleration uses signed backward differences of ECEF speed; the
simulation comparison uses the same telemetry time intervals, including gravity.
This keeps the two acceleration definitions separate
without counting both at one timestamp. Dynamic pressure is calculated as
`½ρv²` using Earth-fixed speed and the project's atmosphere model. Telemetry
calculations use nominal density; simulation calculations include that case's
atmospheric-density dispersion, including stage two.

The fit dialog exposes **Acceleration error scale [m/s²]** (default **1**) and
**Dynamic pressure error scale [kPa]** (default **5**), alongside altitude
(1000 m) and speed (25 m/s). Smaller scales give stronger mismatch penalties;
all scales must be finite and positive. These settings persist with the case
and appear in the fit report, together with measured/calculated sample counts.
Heat flux is excluded from the fit score.

The GUI stays responsive, displays evaluation progress and best score, and saves
improving candidates throughout the search. **Cancel** stops the worker and loads
its best completed comparison, if one exists. Without a successful comparison,
the destination's previous result is retained. **Fit results** displays fitted
values, bounds, baseline/best errors, synchronization, and evaluation history.
The best candidate appears in the destination case's color on the usual plots,
and telemetry is aligned to that candidate. Fitted values, reports, and search
settings are saved with the GUI session. Run artifacts include `fit_inputs.json`
(with a telemetry snapshot), `fit_report.json`, `fit_history.json`,
`fit_best.pickle`, and the best `solution.pickle`/`inputs.json` under `Results/gui/`.
Closing the GUI retains checkpoint files; it does not resume a search on startup.

The standalone function is in [DispersionFit.py](../DispersionFit.py):

```python
from DispersionFit import fit_dispersion_to_telemetry

fit = fit_dispersion_to_telemetry(
    base_request, telemetry,
    parameters=["FirstStageThrust", "SecondStageThrust"],
    bounds={"FirstStageThrust": (0.9, 1.1), "SecondStageThrust": (0.9, 1.1)},
    max_evaluations=40,
)
best_values = fit["best"]["request"]["dispersion"]
best_simulation = fit["best"]["solution"]
```

The function also accepts progress/checkpoint/cancellation callbacks, an initial
solution for warm starts, explicit phase windows, and solver options. Fitting
finds a best candidate within its evaluation budget; correlated factors and
changes in optimized steering can prevent unique physical identification.

Each computed case displays its payload mass and **S2 propellant left (est.)**.
This estimates propellant remaining after the modeled final orbit-adjustment
burn and payload separation: final `x3` mass minus payload, dispersed second-stage
dry mass, and `propellant_mass_for_final_dv`. Separation itself consumes no fuel
in the model. The value uses the computed case's vehicle, stage partition, and
dry-mass offsets, so editing inputs does not change it before recomputation.
Older results without the final-burn estimate display `unavailable`.

Editing a case keeps its last computed curves visible, with an explicit edited
status. A successful recomputation replaces only that case's curves. Failed or
cancelled recomputations retain its previous result and leave other cases
untouched. Plot summaries and target lines always describe the computed inputs.
First-stage steering uses dashed lines; orbital apogee/perigee use solid/dashed
lines, with dotted/dash-dot target lines in each case's color.

## Telemetry overlays, columns, and reference frames

Use **Load telemetry CSV…** above the plots to select a flight telemetry file.
Telemetry uses a separate color and dashed lines with sample markers; its
**Display telemetry**, **Color**, and **Clear** controls are independent of the
four simulation cases. Loading a replacement file preserves the simulations.
Recognized measurements appear on their matching axes, including the detail
tabs; missing samples remain gaps. Telemetry can also be viewed before solving.

Telemetry acceleration is calculated from ECEF speed using numerical differences:
`a[i] = (v[i] - v[i-1]) / (t[i] - t[i-1])`, in m/s² at the later sample time.
It appears as **Telemetry · dv/dt (ECEF)** on **S2 propulsion** and **Booster**,
alongside any acceleration supplied in the CSV. First-stage telemetry is not
numerically differentiated; **S1 details** keeps its supplied CSV acceleration. Time steps may
be unequal; the first sample, missing/invalid data, and zero-duration intervals
remain gaps. Values retain their sign during deceleration; no smoothing is applied.
On **S2 propulsion**, simulation curves also use the signed rate of change of
speed from the full velocity history, including gravity. With velocity telemetry
shown, simulation velocities are converted to ECEF before differentiation so both
curves share the same reference frame; otherwise simulation uses ECI. Each burn
is differentiated separately across fairing separation. This is tangential
acceleration (`d|v|/dt`), not the norm of the acceleration vector. First-stage and
booster simulation **Specific acceleration** excludes gravity. Both endpoints
must fall inside the plotted flight-phase window.

When altitude and speed samples are both available, stage-one and booster
telemetry dynamic pressure is calculated as `q = 0.5 * rho(h) * V²` and shown
in kPa. The **Booster** tab also includes an empirical heat-flux plot for both
simulation and telemetry: `heat_flux = k * sqrt(rho(h)) * V³`, in kW/m², using
the vehicle model's heating coefficient (currently `k = 2e-4`). These calculations
use the project's log-interpolated atmosphere and Earth-fixed speed as the
no-wind atmosphere-relative speed. Telemetry estimates use nominal density;
each simulated case includes its own `AtmosphereDensity` dispersion.

Calculated curves are labelled **Telemetry · derived**. Missing altitude/speed
samples and invalid speeds remain gaps. Supplied `dynamic_pressure_kpa`/`_pa`
and `heat_flux_kw_m2`/`heat_flux_w_m2` readings remain separate **Telemetry · CSV**
curves, so they can also be compared with the calculated estimates. Stage
selection, time shifts, display toggles, and case colors apply to these plots.

Telemetry extraction and the revised files in `falcon9_telemetry/` use three
independent phase groups:

| Phase | CSV columns |
| --- | --- |
| Stage 1, before separation | `velocity1_kmh`, `altitude1_km`, `acceleration1_g` |
| Stage 2, upper stage | `velocity2_kmh`, `altitude2_km` |
| Booster return, ASDS/RTLS | `velocity3_kmh`, `altitude3_km` |

The first two columns are `t_video_sec` and `time_str_primary`. In
`ExtractTelemetry.py`, `START_SEP_SEC` (or CLI `--separation`) is the video time
at which stage 1 ends. Samples before that time populate group 1; samples at or
after it populate groups 2 and 3 concurrently. Inactive groups stay blank;
EXP leaves group 3 blank throughout. The extraction preview plots show separate
stage-one, upper-stage, and booster velocity/altitude curves.

`TELEMETRY_ROI_PHASE3` defines the upper-stage-only layout after booster landing.
Set `START_PHASE3_SEC` or pass `--landing SECONDS` (alias `--phase3-start`) to
switch layouts at that original broadcast timestamp. It defaults to `None`
until the landing/layout-change time is configured. At and after this time,
only `velocity2`, `altitude2`, and `time` are read; upper-stage measurements
continue in `velocity2_kmh` / `altitude2_km`, and booster columns stay blank.
Absent booster gauges no longer cause OCR correction prompts. Phase 3 defaults
to the left-side speed/altitude crops; tune its independent ROI coordinates
for the broadcast. `--preview --start SECONDS --landing SECONDS` uses the same
layout selection as extraction. Landing time must not precede separation.

The GUI automatically selects **Phase columns** for these files. The loader,
plots, synchronization, and fit use the numbered columns directly, so stage-one
readings never fill gaps in the upper-stage or booster histories. Fitting uses
supplied stage-one acceleration; upper-stage acceleration and ascent dynamic
pressure are calculated where no measurement is supplied. Acceleration and
pressure penalties apply only to ascent. Booster altitude/speed contribute for
ASDS/RTLS; EXP ignores booster readings.

Older unnumbered and raw extraction columns remain supported, including
`speed_kmh`, `altitude_km`, and `acceleration_g`. Other files
can use `time_s` or `mission_time_s` and unit-labelled measurements. Examples
include `speed_mps`, `altitude_m`, `mass_kg`, `thrust_n`, `thrust_factor`,
`angle_of_attack_deg`, `dynamic_pressure_kpa`, `isp_s`, and
`specific_acceleration_mps2`. The full recognized column list is in
`TelemetryCSV.py` (`CHANNELS` and `NUMBERED_CHANNELS`). Stage-specific columns can use `stage1_`,
`stage2_`, or `booster_` prefixes (also `s1_` / `s2_`).

**Column routing** selects phase columns directly or assigns legacy unprefixed
readings to stage 1/booster, stage 2, or booster. Explicit numbered/prefixed stage
columns take precedence. With **Phase columns** routing, telemetry displays its
full observed history, including booster landing readings later than the simulated landing.
Legacy primary readings shared between stage one and booster are limited to the
union of the displayed simulations' respective flight time ranges for routing.
Mission timestamps support signed `T±HH:MM:SS` and fractional seconds.
Missing mission times use video times aligned to available mission timestamps;
video-only files start at zero and are labelled as video-relative. Enter a
**Shift [s]** and click **Apply** to align telemetry; positive shifts move it later.

Select a computed case and click **Sync to Case N** to align telemetry
by its initial first-stage speed. The GUI finds the first rising telemetry
speed crossing, linearly interpolates its timestamp, and sets
`shift = case_initial_time - interpolated_telemetry_time`. The same shift
applies to all telemetry channels and flight phases. Repeated clicks recalculate
from original CSV times, so shifts do not accumulate. The selected case's
computed result supplies the reference even if its inputs have since been edited.
If no matching ascent interval exists, the GUI reports the issue and preserves
the previous shift. Missing speed samples are skipped for this alignment only;
the plotted data retain their gaps. Select **Stage 1 / booster** for unprefixed
first-stage speeds; explicitly prefixed first-stage columns are also supported.

Velocity telemetry is treated as **ECEF**. When matching velocity telemetry
is displayed, simulated stage-one and booster velocities are rotated from the
launch-local frame to ECEF using each case's launch azimuth. Their speed
magnitudes are unchanged by this rotation. Simulated stage-two velocities are
converted from ECI using `v_ECEF = Rz(-omega*t) * (v_ECI - omega × r_ECI)`.
The Earth rotation term is evaluated at the vehicle's position, not the launch
site. Telemetry speeds are never given an assumed inertial correction.

Comparison speed plots are labelled **ECEF speed**, and stage-one velocity
component plots use ECEF X/Z. CSV vector columns may be named `ecef_vx_mps`,
`ecef_vy_mps`, `ecef_vz_mps` (or `vx_mps`, `vy_mps`, `vz_mps`), with the usual
stage prefixes. Complete vectors provide speed by their norm; missing vector
samples can fall back to the CSV's scalar speed. The sync button likewise
compares ECEF speed. Hiding or clearing telemetry restores the simulation's
original local/ECI plots. Orbital diagnostics and explicitly labelled ECI thrust
quantities retain their original definitions. Pressure and heat-flux estimates
continue to use the original ECEF/atmosphere-relative speed.

Altitudes are above the model's Earth reference surface; orbital apogee/perigee
CSV columns are altitudes, and acceleration in g converts using 9.80665 m/s².
Angles and thrust components must use the frame labelled on the plot.

## Plot tabs and solver controls

Results appear in **First stage** and **Second stage** tabs. Selecting ASDS
(drone ship) or RTLS (return to launch site) adds a **Booster** tab when its result is displayed.
Additional **S1 details**, **S2 propulsion**, and **S2 orbit** tabs show:

- Stage 1: specific impulse, specific acceleration, angle of attack, local
  horizontal/vertical velocities, and flight angle relative to the local X axis.
- Stage 2 propulsion: specific impulse, speed acceleration including gravity, thrust-to-ECI-
  velocity angle, and the three ECI thrust components.
- Stage 2 orbit: geocentric radius, radial velocity, transverse speed, flight
  angle relative to the local horizon, eccentricity, and specific orbital energy.

All detail tabs overlay the displayed cases using their assigned colors. Stage 2
curves cover both sides of fairing separation. Specific acceleration excludes
gravity; orbital diagnostics use the model's Earth gravitational parameter.
Undefined angles at zero speed or zero thrust appear as gaps in the curves.

The vehicle selector also supports Starship, Starship V3 (configuration 3), and
New Glenn (configuration 4). New Glenn uses the existing upgraded 7×2 model in
`LV_Type_scaled.py`: seven BE-4 engines and two BE-3U engines. Its masses,
specific impulses, aerodynamic coefficients, and recovery limits include
engineering estimates. Select New Glenn and use **New vehicle…** to create
an editable copy of these parameters.
Each tab has Matplotlib controls
for zooming, panning, and saving plots. Settings are locked during a run; the
solver runs in a separate process, with live output and a **Cancel** button.
Only converged solutions are plotted; failed runs display their solver status.
Each run saves its exact inputs, solver log, and result pickle in a unique
folder under `Results/gui/`. The window requires a desktop display and Python
Tk bindings; no additional pip packages are needed.

Run regression checks with `MPLBACKEND=Agg python3 -m unittest discover -s tests -v`.
Install `requirements.txt` before running the checks; no additional test framework is needed. They exercise dynamics,
sensitivity sweeps, and result/warm-start round trips without requiring IPOPT
convergence.

## Solver configuration and initial guesses

Click **Run with built-in initial guess** beneath the Run/Recompute button to
start the selected case without reusing its previous trajectory. This runs
immediately with the current settings and regenerates the built-in seed. The
previous result stays available while it computes. Normal Run/Recompute still
reuses a compatible successful trajectory; other cases are unaffected.

`LV_Optimization.SolveOptimiztion` accepts `ipopt_options` to override IPOPT
settings, for example `{'linear_solver': 'mumps', 'max_iter': 250}`. The default
uses MA97 when `/usr/local/lib/libcoinhsl.so` exists, otherwise MUMPS.
`LV_IPOPT_LINEAR_SOLVER` and `LV_IPOPT_HSL_LIBRARY` can override those defaults.
Plotting respects Matplotlib's configured backend, including `MPLBACKEND=Agg`.

After calculating each phase's initial guess, `SolveOptimiztion` prints a
constraint check using the actual CasADi constraints and their bounds. Reports
identify violated constraints, node/state components, values, bounds, and the
excess or shortfall in physical units where applicable, alongside the residual
in solver units. Dynamics and state equalities show residuals against zero.
Checks include phase transitions, terminal constraints, and all modeled booster
return segments. Nonfinite values are flagged explicitly. A supplied warm start
receives a separate check after it replaces the generated guesses. Feasibility
uses a `1e-6` tolerance in solver units; the checks do not modify guesses or
prevent solving. Output also appears in the GUI solver log. Pass
`initial_guess_diagnostics=False` to suppress these reports independently of
IPOPT verbosity.

Generated guesses keep each trajectory, its controls, and its propagated time
step together, including when a duration search reaches its iteration limit.
Incomplete or nonfinite candidates are discarded. Searches retain the best
complete candidate by worst normalized constraint violation, with mean squared
error as a tie-breaker. Ranking runs even when printed diagnostics are disabled.
First-stage ranking also accounts for the recovery fuel budget. Fixed-payload
guesses use the entire requested payload.

Launch azimuth is fitted within the optimizer's heading bounds using the actual
local-to-ECI transform, launch latitude, and Earth rotation. When direct injection
cannot reach the requested inclination, the closest permitted heading is used.
The nominal parking orbit uses the configured perigee altitude; its final-burn
estimate includes plane change and the same 0.99 Isp adjustment as the optimizer.
The reserve calculation budgets enough mass before the burn to leave the dry
stage and payload afterward. Candidate scoring and optimization share the same
final-burn calculation.

Recovery starts from propagated heuristic seeds and jointly fits coast and burn
durations, reentry throttle, and landing feedback gain. RTLS also fits boostback
duration and direction using the full propagated return trajectory. A bounded
least-squares fit evaluates the actual recovery constraints, including pressure,
heat flux, landing position/speed, and dry mass, using physical reference scales.
The best complete candidate, including the seed, is retained. Reentry begins
at or above 70 km, and thrust stays within the optimizer's bounds. This fit
reduces initial infeasibility but does not guarantee a feasible trajectory;
remaining violations are still shown by the constraint reports.

## Result files and warm starts

The GUI worker writes results, inputs, and solver logs to unique run directories
under `Results/gui/`. The standalone `SolveOptimiztion` method returns its result
dictionary; its automatic `output_dir` saving block is currently commented out.
The headless example in the [README](../README.md#running-without-the-gui) saves
that dictionary explicitly. Results contain configuration and dispersion
metadata, diagnostics, and solver status.

New results are marked `solution_units='SI'`: states, thrusts, and time steps
are stored in physical units. Warm starts also accept older unmarked result
dictionaries, converting their scaled `dt4_landing` and `u4_reentry` fields.
Legacy reentry controls are interpreted using the current model's thrust scale;
use matching vehicle/engine settings when importing an old result.
Sensitivity sweeps accept every `DispesrionFactorsType` field, plus the legacy
`StagePartition` alias for `StagePartitionDelta`; unknown names raise an error.

## Video extraction and optional PaddleOCR

Starlink telemetry extraction can run without GUI windows and accepts video
times in seconds. For a short check of your own local broadcast (videos are not included):

```bash
PYTHONPATH= MPLBACKEND=Agg .venv/bin/python StarlinkExtract.py \
  --video path/to/broadcast.mp4 \
  --start 610 --end 620 --output-dir /tmp/starlink-check --no-plot --save-raw
```

Use `--preview` to inspect crop rectangles, `--debug` to display OCR while
extracting, `--sample-fps` to adjust sampling, and `--separation` to set the
video timestamp where stage 2 telemetry appears. Crops automatically scale
from `ROI_REFERENCE_SIZE` (3840x2160) to the input video size; a different
broadcast layout still requires tuning the ROI settings. `--save-raw` writes
a separate CSV containing selected OCR text and unfiltered readings. The
main telemetry CSV keeps its existing seven columns for simulation comparison.
With no `--video`, the script uses or downloads the configured broadcast.

`ExtractTelemetry.py` reads each active gauge with Tesseract first. A missing,
out-of-range, or implausible reading is retried on the same crop with PaddleOCR's
`en_PP-OCRv5_mobile_rec` model. Only if neither reader produces a valid reading
does extraction show the crop and ask for a manual value. The fallback loads
once, on its first use, and runs on CPU. Install its dependencies with:

```bash
PYTHONPATH= .venv/bin/python -m pip install -r requirements-ocr.txt
```

The first fallback use downloads the model weights to `.cache/paddleocr`;
later runs reuse the cache. `PADDLE_PDX_CACHE_HOME` can override that location.
PaddleOCR confidence must meet `PADDLE_OCR_MIN_CONFIDENCE` (default 0.8), and its
readings pass the same range and continuity checks as Tesseract. If the fallback
cannot load or read a crop, the script reports the error before manual input.
Each sampled frame prints an info line with the validated telemetry. With
`--save-raw`, the diagnostic CSV preserves Tesseract text in `raw_*` columns and
adds `paddle_*` columns for attempted fallback readings.

For `ExtractTelemetry.py`, `START_TIME_SEC` and `END_TIME_SEC` also select the
download interval, so a new `VIDEO_FILENAME` contains only that part of the
broadcast. Override them with `--start` / `--end` or `--t1` / `--t2`:

```bash
PYTHONPATH= .venv/bin/python ExtractTelemetry.py \
  --t1 604 --t2 1130 --separation 755
```

Without `--video`, this downloads the configured `VIDEO_URL` directly into
`VIDEO_FILENAME` using [yt-dlp's time-range download option](https://github.com/yt-dlp/yt-dlp#usage-and-options)
and ffmpeg. The adjacent `.mp4.clip.json` file records the clip's original start
and end times. Keep it with the clip: CSV `t_video_sec` values and `--separation`
continue to use the original broadcast clock, even though the clip starts at
local time zero. Preview also seeks within the clip correctly. A cached clip
can be reused for any interval it contains; use another `VIDEO_FILENAME` when
requesting a different broadcast or an interval outside that clip. Existing
videos without clip metadata are treated as full videos and reused without
being overwritten. `--video path/to/video.mp4` uses an existing local video.
The telemetry CSV and optional `_raw.csv` use that video's basename under
`--output-dir`.

## Known verification limits

Regression checks cover standalone result-file saving, GUI sensitivity state,
optimizer initialization, and supported telemetry CSV formats. Display-dependent
checks skip when a display is unavailable. These checks do not establish
convergence of every complete launch/recovery optimization.

The telemetry loader also accepts comparison exports, ignores their commented
metadata, and restores only measured telemetry on the exported time axis.
Raw acquisition logs such as `flight15-raw.csv` require selecting a vehicle and
mapping the time and measurement units before import; they are not treated as
unit-labelled extracted telemetry.

## Smooth final maneuver and regularized landing thrust

The deployment maneuver now optimizes its ECI post-burn velocity explicitly;
plane-change Δv remains included in the propellant reserve. The parking-apogee
geometry also supports circular parking orbits without selecting an apsidal
direction through an eccentricity-vector division. Direct injection reserves
no later-burn propellant.

Booster landing uses throttle-only control with thrust opposite velocity.
Return thrust is regularized as `-T * V / (sqrt(V·V + eps²) + eps)`, with
`eps = 0.001 m/s`. Smoothing the norm also keeps derivatives finite at exactly
zero velocity. Saved cases with an old landing-angle field can still seed the
optimizer; that field is ignored. Integrated plots show retrograde landing
thrust–velocity angles, and orbit plots use the optimized maneuver vectors.

The physical load limits are unchanged. A 1 mm/s regularization keeps the burn
Δv norm and near-zero-speed return terms differentiable. See
[the convergence diagnosis](CONVERGENCE_DIAGNOSIS.md) for checks and remaining
cold-start limitations.
