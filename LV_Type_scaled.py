#!/usr/bin/env python3

from LaunchSites import parse_launch_site
from dataclasses import dataclass, field
import numpy as np
import scipy as sp
import casadi as ca
import Atmosphere_Type as Atm_Type
from VehicleDefinitions import VEHICLE_PARAMETERS, validate_vehicle_definition

@dataclass
class PythonMsg:
    '''
    base class for creating types and messages in python
    '''
    def __setattr__(self,key,value):
        '''
        Overloads default atribute-setting functionality
          to avoid creating new fields that don't already exist
        This exists to avoid hard-to-debug errors from accidentally
          adding new fields instead of modifying existing ones

        To avoid this, use:
        object.__setattr__(instance, key, value)
        ONLY when absolutely necessary.
        '''
        if not hasattr(self,key):
            raise TypeError (f'Not allowed to add new field "{key}" to class {self}')
        else:
            object.__setattr__(self,key,value)


@dataclass
class DispesrionFactorsType(PythonMsg):
    '''
    base class for creating types and messages in python
    '''
    FirstStageIsp: int = field(default = 1.0)
    SecondStageIsp: int = field(default = 1.0)
    FirstStageThrust: int = field(default = 1.0)
    SecondStageThrust: int = field(default = 1.0)
    FirstStageCx0: int = field(default = 1.0)
    BoosterStageCx0: int = field(default = 1.0)
    FirstStage_EmptyMass: int = field(default = 0.0)
    SecondStage_EmptyMass: int = field(default = 0.0)
    FirstStage_PropMass: int = field(default = 0.0)
    SecondStage_PropMass: int = field(default = 0.0)
    AtmosphereDensity: int = field(default = 1.0)
    LaunchAltDelta: int = field(default = 0.0)
    StagePartitionDelta: int = field(default = 0.0)

@dataclass
class VLType(PythonMsg):
    '''
    base class for creating types and messages in python
    '''
    # Falcon 9 Database
    N: int = field(default = 60)
    stage: int = field(default = 2)
    Diameter: float = field(default = 3.66)

    #Mass Properties
    EmptyFirstStageMass: float = field(default = 25.6 * 10**3)
    EmptySecondStageMass: float = field(default = 4.0 * 10**3)
    # PayloadMass: float = field(default = 22.8 * 10**3)
    FirstStagePropellentMass: float = field(default = 395.7 * 10**3)
    SecondStagePropellentMass: float = field(default = 92.670 * 10**3)
    LV_total_mass: float = field(default = 0.0)
    FirstStage_EmptyMass: float = field(default = 0.0)
    SecondStage_EmptyMass: float = field(default = 0.0)
    SecondStage_FullMass: float = field(default = 0.0)
    FairingMass: float = field(default = 1.9 * 10**3) # [kg]
    TotalPropellentMass: float = field(default = 0.0) # [kg]
    
    #Launch Site - Kennedy Space Center
    LaunchLatitude: float = field(default = 28.6) # [deg]
    LaunchLongitude: float = field(default = -80.6) # [deg]
    LaunchAltitude: float = field(default = 0.0) # [m]
    atmosphere: Atm_Type.AtmosphereType = field(default=None)

    #Aerodynamic Properties
    Sref: float = field(default = 0.0)
    FirstStage_CLa: float = field(default = 0.5) # [1/rad]
    FirstStage_Cd0: float = field(default = 0.5)
    FirstStage_Cda2: float = field(default = 3.0)
    FirstStage_MaxAlpha: float = field(default = 0.1745) # [rad]
    FairingSeparationAltitude: float = field(default = 85.0 * 10**3) # [m]
    FirstStage_MaxDynamicPressure: float = field(default = 30.0 * 10**3) # [Pa]
    FirstStage_StageSeparationMaxDynamicPressure: float = field(default = 0.5 * 10**3) # [Pa]
    FirstStage_MaxQdynAlpha: float = field(default = 5.0 * 10**3) # [Pa]

    Booster_Cd0: float = field(default = 1.6)
    Booster_MaxDynamicPressure: float = field(default = 70.0 * 10**3) # [Pa]
    Booster_MaxHeatFlux: float = field(default = 110.0 * 10**3) # [Pa]
    Booster_k_empirical: float = field(default = 2.0e-4) # [-]

    #Propulsion Properties
    FirstStage_SL_Isp: float = field(default = 282.0) # [s]
    FirstStage_Vac_Isp: float = field(default = 305.0) # [s]
    FirstStage_SL_Thrust: float = field(default = 845.0 * 10**3 * 9) # [N]
    FirstStage_Vac_Thrust: float = field(default = 914.0* 10**3 * 9) # [N]
    FirstStage_MinThrust_Factor: float = field(default = 0.57) # [-]
    FirstStage_MinThrust_IspFactor: float = field(default = 0.98) # [-]
    FirstStage_Ae: float = field(default = 43.79) # [m^2]
    
    SecondStage_CoastTimeAfterSep: float = field(default = 10.0) # [sec]
    SecondStage_Thrust: float = field(default = 981.0 * 10**3) # [N]
    SecondStage_Vac_Isp: float = field(default = 348.0) # [s]
    SecondStage_MinThrust_Factor: float = field(default = 0.638) # [-]
    SecondStage_MinThrust_IspFactor: float = field(default = 0.975) # [-]

    # Optional generic third stage. A zero propellant mass disables it.
    ThirdStage_EmptyMass: float = field(default = 0.0)
    ThirdStage_PropellentMass: float = field(default = 0.0)
    ThirdStage_Thrust: float = field(default = 0.0)
    ThirdStage_Vac_Isp: float = field(default = 0.0)
    ThirdStage_MinThrust_Factor: float = field(default = 0.0)
    ThirdStage_MinThrust_IspFactor: float = field(default = 0.0)
    ThirdStage_CoastTimeAfterSep: float = field(default = 0.0)
    ThirdStage_FullMass: float = field(default = 0.0)

    Payload_Max_acc: float = field(default = 3.75*9.81) # [m/s^2]
    # Scale used only for the payload optimization variable.  Keep this
    # separate from scaleX[4], which scales the propagated vehicle mass state.
    PayloadMassScale: float = field(default = 100000.0) # [kg]

    #Gravity and earth properties
    g0: float = field(default = None)
    R0: float = field(default = 6378137.0) # [m]
    e: float = field(default = 0.0) # [-] earth eccentricity 0.081819190842622
    omega_earth: float = field(default = 7.2921159e-5) # [rad/s] earth rotation rate
    mu: float = field(default = 3.986004418e14) # [m^3/s^2] earth gravitational parameter

    # Parking Orbit:
    ParkingOrbit_PerigeeAlt: float = field(default = 150.0 * 10**3) # [m^3/s^2] earth gravitational parameter

    nx: int = field(default=5)
    nu: int = field(default=2)
    dynamics: ca.Function = field(default=None)
    dynamics_kp1: ca.Function = field(default=None)
    dynamics_isp: ca.Function = field(default=None)
    dynamics_kp1_isp: ca.Function = field(default=None)
    dynamics_p: ca.Function = field(default=None)
    dynamics_kp1_p: ca.Function = field(default=None)
    specific_acc_p: ca.Function = field(default=None)
    dynamic_pressure_p: ca.Function = field(default=None)
    local_to_eci_p: ca.Function = field(default=None)
    dynamics_kp1_M50: ca.Function = field(default=None)
    dynamics_kp1_M20: ca.Function = field(default=None)
    dynamics_kp1_M10: ca.Function = field(default=None)
    dynamics_kp1_M50_p: ca.Function = field(default=None)
    dynamics_kp1_M20_p: ca.Function = field(default=None)
    heat_flux_p: ca.Function = field(default=None)
    local_to_eci_func: ca.Function = field(default=None)
    specific_acc_fun: ca.Function = field(default=None)
    dynamic_pressure_fun: ca.Function = field(default=None)
    heat_flux_fun: ca.Function = field(default=None)

    ISP_calc: ca.Function = field(default=None)

    scaleX: list = field(default=None)
    scaleU: list = field(default=None)
    scaleT: list = field(default=None)

    def __post_init__(self):
        # Mass Properties - without payload
        self.ThirdStage_FullMass = self.ThirdStage_EmptyMass + self.ThirdStage_PropellentMass
        self.LV_total_mass = (self.EmptyFirstStageMass + self.EmptySecondStageMass
                              + self.FirstStagePropellentMass + self.SecondStagePropellentMass
                              + self.ThirdStage_FullMass + self.FairingMass)
        self.FirstStage_EmptyMass = self.LV_total_mass - self.FirstStagePropellentMass
        self.SecondStage_FullMass = self.EmptySecondStageMass + self.SecondStagePropellentMass + self.FairingMass
        self.SecondStage_EmptyMass = self.EmptySecondStageMass
        # Retain the historical meaning used by StagePartitionDelta: stages 1+2.
        self.TotalPropellentMass = self.FirstStagePropellentMass + self.SecondStagePropellentMass
        self.Sref = np.pi * (self.Diameter/2)**2
        self.g0 = self.mu / self.R0**2

    def ApplyLaunchSite(self, launch_site=None):
        site = parse_launch_site(launch_site)
        self.LaunchLatitude = site["latitude"]
        self.LaunchLongitude = site["longitude"]
        self.LaunchAltitude = site["altitude"]

    def RK4(self, f, x, u, h, M = 1):
        hM = h/M
        for _ in range(M):
            k1 = f(x, u)
            k2 = f(x + hM/2 * k1, u)
            k3 = f(x + hM/2 * k2, u)
            k4 = f(x + hM * k3, u)
            x = x + hM/6 * (k1 + 2*k2 + 2*k3 + k4)
        return x
    
    def local_to_alt(self, x):
        return np.sqrt(x[0]**2 + (self.R0 + x[1])**2) - self.R0
    
    def eci_to_alt(self, x):
        # local origin in ECI:
        lat = np.deg2rad(self.LaunchLatitude)
        lon = np.deg2rad(self.LaunchLongitude)

        # local origin altitude
        R =  self.R0 / np.sqrt(1 - self.e**2 * np.sin(lat)**2)

        return np.sqrt(x[0]**2 + x[1]**2 + x[2]**2) - R
    def scale_x(self, x):
        return ca.vertcat(*[x[i] / self.scaleX[i] for i in range(len(self.scaleX))])
    def scale_u(self, u):
        return ca.vertcat(*[u[i] / self.scaleU[i] for i in range(len(self.scaleU))])
    def scale_t(self, t):
        return t / self.scaleT
    def unscale_x(self, x):
        return ca.vertcat(*[x[i] * self.scaleX[i] for i in range(len(self.scaleX))])
    def unscale_u(self, u):
        return ca.vertcat(*[u[i] * self.scaleU[i] for i in range(len(self.scaleU))])    
    def unscale_t(self, t):
        return t * self.scaleT
    
    def StarShipDatabase(self):
        self.Diameter = 9.0  # Starship outer diameter in meters

        # Mass Properties
        self.EmptyFirstStageMass = 275.0 * 10**3      # Super Heavy dry mass [kg]
        self.EmptySecondStageMass = 85.0 * 10**3      # Starship (upper stage) dry mass [kg]
        self.FirstStagePropellentMass = 3250.0 * 10**3 # Super Heavy propellant [kg]
        self.SecondStagePropellentMass = 1500.0 * 10**3# Starship propellant [kg]
        self.FairingMass = 0.0

        # Aerodynamic Properties
        self.FirstStage_CLa = 0.4  # Less lift from cylindrical shape
        self.FirstStage_Cd0 = 0.8  # More drag due to wider diameter
        self.FirstStage_Cda2 = 3.5
        self.FirstStage_MaxAlpha = np.deg2rad(10.0)  # [rad]
        self.FirstStage_MaxDynamicPressure = 30.0e3  # [Pa]
        self.FirstStage_StageSeparationMaxDynamicPressure = 2.0e3  # [Pa]

        self.Booster_Cd0 = 1.6  # with grid fins
        self.Booster_MaxDynamicPressure = 100.0 * 10**3  # [Pa]
        self.Booster_MaxHeatFlux = 150.0 * 10**3  # [W/m^2]
        self.Booster_k_empirical = 2.0e-4

        # Propulsion Properties
        self.FirstStage_SL_Isp = 327.0  # Raptor 2 sea-level [s]
        self.FirstStage_Vac_Isp = 347.0  # Raptor 2 vacuum [s]
        self.FirstStage_SL_Thrust = 2256.3 * 10**3 * 33  # ~33 Raptors on Super Heavy [N]
        self.FirstStage_Vac_Thrust = 2394.3 * 10**3 * 33  # estimated [N]
        self.FirstStage_MinThrust_Factor = 0.5  # [-]
        self.FirstStage_MinThrust_IspFactor = 0.85
        self.FirstStage_Ae = 43.8  # est. total Ae for all engines [m^2]
        self.FairingSeparationAltitude = 80.0 * 10**3 # [m]

        self.SecondStage_CoastTimeAfterSep = 0.0
        self.SecondStage_Thrust = 2300.0 * 10**3 * 3 + 2394.3 * 10**3 * 3  # 3 vacuum and 3 SL variants [N]
        self.SecondStage_Vac_Isp = (3*self.FirstStage_Vac_Thrust*380.0 + 3*self.SecondStage_Thrust*347.0)/(3*self.FirstStage_Vac_Thrust + 3*self.SecondStage_Thrust)
        self.SecondStage_MinThrust_Factor = 0.5
        self.SecondStage_MinThrust_IspFactor = 0.85
        self.SecondStage_CoastTimeAfterSep: 1.0 # [sec]


        self.__post_init__()

    def StarShipV3Database(self):
        """Apply the Starship V3 vehicle assumptions.

        SpaceX publishes V3 propellant capacity and total thrust, but not dry
        mass, aerodynamic coefficients, or specific impulse. Start with the
        existing Starship assumptions for those values and replace the
        published V3 quantities.
        """
        self.StarShipDatabase()

        # Starship V3 published capacities.
        self.FirstStagePropellentMass = 3650.0 * 10**3
        self.SecondStagePropellentMass = 1600.0 * 10**3

        # Raptor 3/Starship V3 published thrust. tf is converted to newtons
        # with standard gravity; vacuum booster thrust uses 33 x 275 tf.
        tonne_force = 1000.0 * 9.80665
        self.FirstStage_SL_Thrust = 8240.0 * tonne_force
        self.FirstStage_Vac_Thrust = 33.0 * 275.0 * tonne_force
        self.SecondStage_Thrust = 1614.0 * tonne_force

        self.__post_init__()

    def NewGlennDatabase(self):
        """Apply New Glenn 7x2 upgraded vehicle parameters.

        Propellant masses, dry masses, aerodynamic coefficients and
        specific impulses include engineering estimates.
        """

        # Geometry
        self.Diameter = 7.0  # [m]

        # Mass properties [kg] - estimates
        self.EmptyFirstStageMass = 55.0e3
        self.EmptySecondStageMass = 25.0e3
        self.FirstStagePropellentMass = 1230.0e3
        self.SecondStagePropellentMass = 230.0e3
        self.FairingMass = 7.0e3

        # Aerodynamics - estimates
        self.FirstStage_CLa = 0.45
        self.FirstStage_Cd0 = 0.6
        self.FirstStage_Cda2 = 3.0
        self.FirstStage_MaxAlpha = np.deg2rad(15.0)
        self.FirstStage_MaxDynamicPressure = 30.0e3
        self.FirstStage_StageSeparationMaxDynamicPressure = 1.0e3
        self.FirstStage_MaxQdynAlpha = 5.0e3
        self.FairingSeparationAltitude = 100.0e3

        # Booster recovery - estimates
        self.Booster_Cd0 = 1.6
        self.Booster_MaxDynamicPressure = 80.0e3
        self.Booster_MaxHeatFlux = 120.0e3
        self.Booster_k_empirical = 2.0e-4

        # First stage: 7 x BE-4
        self.FirstStage_SL_Isp = 310.0
        self.FirstStage_Vac_Isp = 340.0
        self.FirstStage_SL_Thrust = 2846.0e3 * 7

        # Estimated vacuum thrust, consistent with mass flow
        self.FirstStage_Vac_Thrust = self.FirstStage_SL_Thrust * self.FirstStage_Vac_Isp / self.FirstStage_SL_Isp

        self.FirstStage_MinThrust_Factor = 220.0 / 640.0
        self.FirstStage_MinThrust_IspFactor = 0.98
        self.FirstStage_Ae = (self.FirstStage_Vac_Thrust - self.FirstStage_SL_Thrust) / 101325.0

        # Second stage: 2 x BE-3U
        self.SecondStage_Thrust = 890.0e3 * 2
        self.SecondStage_Vac_Isp = 445.0
        self.SecondStage_MinThrust_Factor = 0.5
        self.SecondStage_MinThrust_IspFactor = 0.99
        self.SecondStage_CoastTimeAfterSep = 8.0

        # Payload acceleration limit
        self.Payload_Max_acc = 4.0 * 9.81

        # Derived mass and aerodynamic properties
        self.__post_init__()

    def Falcon9TrueDatabase(self):
        """Apply the Falcon 9 True parameters promoted from the saved GUI vehicle.

        Values are model assumptions from the custom vehicle library, in SI.
        """
        self.Diameter = 3.66
        self.EmptyFirstStageMass = 27100.0 # [kg]
        self.EmptySecondStageMass = 4000.0 # [kg]
        self.FirstStagePropellentMass = 392700.0 # [kg]
        self.SecondStagePropellentMass = 92670.0 # [kg]
        self.FairingMass = 1900.0 # [kg]
        self.FirstStage_SL_Isp = 266.0 # [s]
        self.FirstStage_Vac_Isp = 280.5 # [s]
        self.FirstStage_SL_Thrust = 7015389.0 # [N]
        self.FirstStage_Vac_Thrust = 7577892.0 # [N]
        self.FirstStage_MinThrust_Factor = 0.57
        self.FirstStage_MinThrust_IspFactor = 0.98
        self.FirstStage_Ae = 43.79
        self.SecondStage_Thrust = 892405.15
        self.SecondStage_Vac_Isp = 350.0
        self.SecondStage_MinThrust_Factor = 0.638
        self.SecondStage_MinThrust_IspFactor = 0.975
        self.FirstStage_CLa = 0.5
        self.FirstStage_Cd0 = 0.5
        self.FirstStage_Cda2 = 3.0
        self.FirstStage_MaxAlpha = 0.1745
        self.FairingSeparationAltitude = 85000.0
        self.FirstStage_MaxDynamicPressure = 30000.0
        self.FirstStage_StageSeparationMaxDynamicPressure = 500.0
        self.FirstStage_MaxQdynAlpha = 5000.0
        self.Booster_Cd0 = 2.0
        self.Booster_MaxDynamicPressure = 70000.0
        self.Booster_MaxHeatFlux = 110000.0
        self.Booster_k_empirical = 0.0002
        self.SecondStage_CoastTimeAfterSep = 10.0
        self.Payload_Max_acc = 36.7875
        self.ParkingOrbit_PerigeeAlt = 150000.0
        self.__post_init__()

    def ElectronDatabase(self):
        """Apply the fixed Electron + Curie engineering model in SI units.

        The stage masses, effective thrust factors and ascent drag area were
        promoted from the reviewed Flight 40 ``We Love the Nightlife`` fit in
        ``LaunchVehicleOptimization_training/experiments/electron_flight40_fit.json``.
        Published Rutherford thrust and Isp remain visible as the base values;
        the fitted thrust factors convert them to the effective constant thrust
        used by this simplified optimizer. Curie parameters remain engineering
        assumptions and are not part of that ascent calibration.
        """
        self.Diameter = 1.2
        # The first-stage dry mass absorbs the 1 g rounding residual so the
        # complete vehicle still closes at exactly 13,000 kg.
        self.EmptyFirstStageMass = 1020.873
        self.EmptySecondStageMass = 225.617
        self.FirstStagePropellentMass = 9199.723
        self.SecondStagePropellentMass = 2419.787
        self.FairingMass = 44.0
        self.FirstStage_SL_Isp = 303.0
        self.FirstStage_Vac_Isp = 311.0
        # Effective thrusts: published Rutherford values multiplied by the
        # fitted Flight-40 thrust factors, then rounded to 1e-3 N.
        self.FirstStage_SL_Thrust = 191521.783
        self.FirstStage_Vac_Thrust = 196578.464
        self.FirstStage_MinThrust_Factor = 1.0
        self.FirstStage_MinThrust_IspFactor = 1.0
        self.FirstStage_Ae = round(
            (self.FirstStage_Vac_Thrust - self.FirstStage_SL_Thrust) / 101325.0, 3)
        self.SecondStage_Thrust = 20606.053
        self.SecondStage_Vac_Isp = 343.0
        self.SecondStage_MinThrust_Factor = 1.0
        self.SecondStage_MinThrust_IspFactor = 1.0
        self.ThirdStage_EmptyMass = 40.0
        self.ThirdStage_PropellentMass = 50.0
        self.ThirdStage_Thrust = 120.0
        self.ThirdStage_Vac_Isp = 290.0
        self.ThirdStage_MinThrust_Factor = 1.0
        self.ThirdStage_MinThrust_IspFactor = 1.0
        self.ThirdStage_CoastTimeAfterSep = 4.0
        self.FirstStage_CLa = 0.5
        # Flight-40 effective CdA=0.917 m^2 divided by Sref.
        self.FirstStage_Cd0 = 0.811
        self.FirstStage_Cda2 = 3.0
        self.FirstStage_MaxAlpha = np.deg2rad(10.0)
        self.FairingSeparationAltitude = 107770.0
        self.FirstStage_MaxDynamicPressure = 30000.0
        self.FirstStage_StageSeparationMaxDynamicPressure = 1000.0
        self.FirstStage_MaxQdynAlpha = 5000.0
        self.Booster_Cd0 = 1.6
        self.Booster_MaxDynamicPressure = 70000.0
        self.Booster_MaxHeatFlux = 110000.0
        self.Booster_k_empirical = 0.0002
        self.SecondStage_CoastTimeAfterSep = 0.5
        self.Payload_Max_acc = 8.0 * 9.80665
        self.PayloadMassScale = 2000.0
        self.ParkingOrbit_PerigeeAlt = 180000.0
        self.__post_init__()

    def ApplyVehicleConfiguration(self, LV_Configuration: int):
        # All vehicles use the common payload scale unless their database
        # explicitly overrides it (Electron does so for its smaller payloads).
        self.PayloadMassScale = 100000.0
        if isinstance(LV_Configuration, dict):
            definition = validate_vehicle_definition(LV_Configuration)
            for name, value in definition['parameters'].items():
                setattr(self, name, value)
            self.__post_init__()
            return
        if LV_Configuration != 6:
            self.ThirdStage_EmptyMass = 0.0
            self.ThirdStage_PropellentMass = 0.0
            self.ThirdStage_Thrust = 0.0
            self.ThirdStage_Vac_Isp = 0.0
            self.ThirdStage_MinThrust_Factor = 0.0
            self.ThirdStage_MinThrust_IspFactor = 0.0
            self.ThirdStage_CoastTimeAfterSep = 0.0
        if LV_Configuration == 1:
            # Configuration 1 is represented by the dataclass defaults rather
            # than a database method. Restore those defaults when this model
            # instance was previously configured as another vehicle.
            for name in VEHICLE_PARAMETERS:
                setattr(self, name, VLType.__dataclass_fields__[name].default)
            self.__post_init__()
            return
        if LV_Configuration == 2:
            self.StarShipDatabase()
            return
        if LV_Configuration == 3:
            self.StarShipV3Database()
            return
        if LV_Configuration == 4:
            self.NewGlennDatabase()
            return
        if LV_Configuration == 5:
            self.Falcon9TrueDatabase()
            return
        if LV_Configuration == 6:
            self.ElectronDatabase()
            return
        raise ValueError(f"Unknown launch vehicle configuration: {LV_Configuration}")

    def ApplyScenarioDispersionToLV(self, DispesrionFactors: DispesrionFactorsType):

        FirstStage_MassRatio = self.EmptyFirstStageMass/self.FirstStagePropellentMass
        SecondStage_MassRatio = self.EmptySecondStageMass/self.SecondStagePropellentMass
        TotalProp = self.FirstStagePropellentMass + self.SecondStagePropellentMass
        NominalPartition = self.FirstStagePropellentMass / TotalProp
        CurrentPartition = NominalPartition + DispesrionFactors.StagePartitionDelta
        self.FirstStagePropellentMass = CurrentPartition * TotalProp
        self.SecondStagePropellentMass = (1-CurrentPartition) * TotalProp
        self.EmptyFirstStageMass = FirstStage_MassRatio * self.FirstStagePropellentMass
        self.EmptySecondStageMass = SecondStage_MassRatio * self.SecondStagePropellentMass


        self.FirstStage_SL_Isp *= DispesrionFactors.FirstStageIsp
        self.FirstStage_Vac_Isp *= DispesrionFactors.FirstStageIsp
        self.SecondStage_Vac_Isp *= DispesrionFactors.SecondStageIsp
        self.FirstStage_SL_Thrust *= DispesrionFactors.FirstStageThrust
        self.FirstStage_Vac_Thrust *= DispesrionFactors.FirstStageThrust
        self.SecondStage_Thrust *= DispesrionFactors.SecondStageThrust        
        self.FirstStage_Cd0 *= DispesrionFactors.FirstStageCx0
        self.Booster_Cd0 *= DispesrionFactors.BoosterStageCx0
        self.EmptyFirstStageMass += DispesrionFactors.FirstStage_EmptyMass
        self.EmptySecondStageMass += DispesrionFactors.SecondStage_EmptyMass
        self.FirstStagePropellentMass += DispesrionFactors.FirstStage_PropMass
        self.SecondStagePropellentMass += DispesrionFactors.SecondStage_PropMass
        self.LaunchAltitude += DispesrionFactors.LaunchAltDelta

        self.__post_init__()

    @property
    def has_third_stage(self):
        return self.ThirdStage_PropellentMass > 0.0
        
@dataclass
class BoosterLaunchVehicle_2D(VLType):
    def __init__(self, atmosphere: Atm_Type.AtmosphereType,
                       LV_Configuration: int, 
                       ScenarioDispersion: DispesrionFactorsType, 
                       N: int = 60, launch_site=None):
        super().__init__()
        self.N = N
        self.atmosphere = atmosphere
        self.ApplyVehicleConfiguration(LV_Configuration)

        self.ApplyLaunchSite(launch_site)
        self.ApplyScenarioDispersionToLV(ScenarioDispersion)
        
        self.scaleX = [1e5, 1e5, 1e3, 1e3, 1e5]
        self.scaleU = [1.0, self.FirstStage_MaxAlpha] 
        self.scaleT = 100.0

        sx = ca.MX.sym('sx')
        sz = ca.MX.sym('sz')
        svx = ca.MX.sym('svx')
        svz = ca.MX.sym('svz')
        sm = ca.MX.sym('sm')
        sTfac = ca.MX.sym('sTfac')
        salpha = ca.MX.sym('salpha')
        sdt = ca.MX.sym('sdt')

        sym_q = ca.vertcat(sx, sz, svx, svz, sm)
        sym_u = ca.vertcat(sTfac, salpha)

        self.nx = sym_q.size1()
        self.nu = sym_u.size1()

        x = sx * self.scaleX[0]
        z = sz * self.scaleX[1]
        vx = svx * self.scaleX[2]
        vz = svz * self.scaleX[3]
        m = sm * self.scaleX[4]
        Tfac = sTfac * self.scaleU[0]
        alpha = salpha * self.scaleU[1]

        # drag coefficient, thrust, and specific impulse, each 1 at the built vehicle.
        booster_p = ca.MX.sym('booster_p', 3)
        Alt = self.local_to_alt(ca.vertcat(x, z, vx, vz, m))
        rho = atmosphere.rho_fun(Alt) * ScenarioDispersion.AtmosphereDensity
        pres = atmosphere.p_fun(Alt)
        g = self.g0 * self.R0 ** 2 / (x**2 + (self.R0 + z) ** 2)
        g_angle = ca.asin(x / (self.R0 + z))
        v2 = vx**2 + vz**2

        Drag = 0.5 * rho * v2 * self.Sref * (self.FirstStage_Cd0 * booster_p[0] + self.FirstStage_Cda2 * alpha ** 2)
        Lift = 0.5 * rho * v2 * self.Sref * (self.FirstStage_CLa * alpha)
        gama_v = ca.atan2(vz, vx)

        vac_thrust = self.FirstStage_Vac_Thrust * booster_p[1]
        sl_thrust = self.FirstStage_SL_Thrust * booster_p[1]
        Thrust = Tfac * (vac_thrust - (vac_thrust - sl_thrust) * pres / atmosphere.p_fun(0))
        Isp = (self.FirstStage_Vac_Isp - (self.FirstStage_Vac_Isp - self.FirstStage_SL_Isp) * pres / atmosphere.p_fun(0)) * (1.0 - (1.0 - self.FirstStage_MinThrust_IspFactor) * (1.0 - Tfac) / (1.0 - self.FirstStage_MinThrust_Factor))

        Fx = -Drag * ca.cos(gama_v) - Lift * ca.sin(gama_v) + Thrust * ca.cos(alpha + gama_v)
        Fz = -Drag * ca.sin(gama_v) + Lift * ca.cos(gama_v) + Thrust * ca.sin(alpha + gama_v)

        dx = vx
        dz = vz
        dvx = Fx / m - g * ca.sin(g_angle)
        dvz = Fz / m - g * ca.cos(g_angle)
        # dm = -Thrust / (Isp * self.g0)
        # dm = -self.FirstStage_Vac_Thrust / (self.FirstStage_Vac_Isp * self.g0) * Tfac / (1.0 - (1.0 - self.FirstStage_MinThrust_IspFactor) * (1.0 - Tfac) / (1.0 - self.FirstStage_MinThrust_Factor))
        dm = -vac_thrust / (self.FirstStage_Vac_Isp * booster_p[2] * self.g0) * Tfac

        dqdt_scaled = ca.vertcat(dx / self.scaleX[0], dz / self.scaleX[1],
            dvx / self.scaleX[2], dvz / self.scaleX[3],
            dm / self.scaleX[4]) * self.scaleT

        sym_sx = ca.vertcat(sx, sz, svx, svz, sm)
        sym_su = ca.vertcat(sTfac, salpha)
        nominal_p = ca.DM.ones(3)
        self.dynamics_p = ca.Function('dynamics_scaled_p', [sym_sx, sym_su, booster_p], [dqdt_scaled])
        booster_step = self.RK4(lambda state, control: self.dynamics_p(state, control, booster_p), sym_sx, sym_su, sdt)
        self.dynamics_kp1_p = ca.Function('dynamics_kp1_scaled_p', [sym_sx, sym_su, sdt, booster_p], [booster_step])
        self.dynamics = ca.Function('dynamics_scaled', [sym_sx, sym_su], [self.dynamics_p(sym_sx, sym_su, nominal_p)])
        self.dynamics_kp1 = ca.Function('dynamics_kp1_scaled', [sym_sx, sym_su, sdt],
                                       [self.dynamics_kp1_p(sym_sx, sym_su, sdt, nominal_p)])
        self.ISP_calc = ca.Function('Isp_calc_scaled', [sym_sx, sym_su], [ca.substitute(Isp, booster_p, nominal_p)])
        self.specific_acc_p = ca.Function('specific_acc_p', [sym_sx, sym_su, booster_p], [ca.sqrt(Fx**2+Fz**2)/m])
        self.specific_acc_fun = ca.Function('Isp_calc_scaled', [sym_sx, sym_su],
                                           [self.specific_acc_p(sym_sx, sym_su, nominal_p)])
        self.dynamic_pressure_p = ca.Function('dynamic_pressure_p', [sym_sx, booster_p], [0.5 * rho * v2])
        self.dynamic_pressure_fun = ca.Function('dynamic_pressure_scaled', [sym_sx],
                                               [self.dynamic_pressure_p(sym_sx, nominal_p)])
        self.heat_flux_fun = ca.Function('heat_flux_scaled', [sym_sx],
                                        [ca.substitute(self.Booster_k_empirical * ca.sqrt(rho) * v2**1.5, booster_p, nominal_p)])

@dataclass
class LaunchVehicle_ECI(VLType):
    def __init__(self, ScenarioDispersion: DispesrionFactorsType, LV_Configuration: int,
                 N = [10, 60], launch_site=None, stage=2):
        super().__init__()

        self.ApplyVehicleConfiguration(LV_Configuration)
        self.ApplyLaunchSite(launch_site)
        self.ApplyScenarioDispersionToLV(ScenarioDispersion)

        if stage not in (2, 3) or stage == 3 and not self.has_third_stage:
            raise ValueError('ECI propulsion stage must be an enabled stage 2 or 3.')
        self.stage = stage
        self.N = N
        thrust = self.SecondStage_Thrust if stage == 2 else self.ThirdStage_Thrust
        vacuum_isp = self.SecondStage_Vac_Isp if stage == 2 else self.ThirdStage_Vac_Isp
        minimum_thrust = (self.SecondStage_MinThrust_Factor if stage == 2
                          else self.ThirdStage_MinThrust_Factor)
        minimum_isp = (self.SecondStage_MinThrust_IspFactor if stage == 2
                       else self.ThirdStage_MinThrust_IspFactor)
        self.scaleX = [1e7, 1e7, 1e7, 1e4, 1e4, 1e4,
                       1e5 if stage == 2 else 1e3]
        self.scaleU = [thrust, thrust, thrust]
        self.scaleT = 100.0

        sx = ca.MX.sym('sx')
        sy = ca.MX.sym('sy')
        sz = ca.MX.sym('sz')
        svx = ca.MX.sym('svx')
        svy = ca.MX.sym('svy')
        svz = ca.MX.sym('svz')
        sm = ca.MX.sym('sm')
        sfx = ca.MX.sym('sfx')
        sfy = ca.MX.sym('sfy')
        sfz = ca.MX.sym('sfz')
        sdt = ca.MX.sym('sdt')

        sym_q = ca.vertcat(sx, sy, sz, svx, svy, svz, sm)
        sym_u = ca.vertcat(sfx, sfy, sfz)

        self.nx = sym_q.size1()
        self.nu = sym_u.size1()

        x = sx * self.scaleX[0]
        y = sy * self.scaleX[1]
        z = sz * self.scaleX[2]
        vx = svx * self.scaleX[3]
        vy = svy * self.scaleX[4]
        vz = svz * self.scaleX[5]
        m = sm * self.scaleX[6]
        fx = sfx * self.scaleU[0]
        fy = sfy * self.scaleU[1]
        fz = sfz * self.scaleU[2]

        g = self.g0 * self.R0 ** 2 / (x**2 + y**2 + z**2)
        if minimum_thrust == 1.0:
            isp_sym = ca.MX.sym('second_stage_isp')
            efficiency = 1.0
        else:
            isp_sym = ca.MX.sym('second_stage_isp')
            efficiency = (self.SecondStage_MinThrust_IspFactor
                        + (1.0 - self.SecondStage_MinThrust_IspFactor)
                        * (ca.norm_2(sym_u) - self.SecondStage_MinThrust_Factor)
                        / (1.0 - self.SecondStage_MinThrust_Factor))

        thrust_sym = ca.MX.sym('second_stage_thrust_scale')

        def rates(isp, thrust_scale):
            dx = vx
            dy = vy
            dz = vz
            dvx = thrust_scale * fx / m - g * x / ca.sqrt(x**2 + y**2 + z**2)
            dvy = thrust_scale * fy / m - g * y / ca.sqrt(x**2 + y**2 + z**2)
            dvz = thrust_scale * fz / m - g * z / ca.sqrt(x**2 + y**2 + z**2)
            dm = -thrust_scale * ca.sqrt(fx**2 + fy**2 + fz**2) / (isp * efficiency * self.g0)
            return ca.vertcat(dx / self.scaleX[0], dy / self.scaleX[1],
                dz / self.scaleX[2], dvx / self.scaleX[3],
                dvy / self.scaleX[4], dvz / self.scaleX[5],
                dm / self.scaleX[6]) * self.scaleT

        sym_sx = ca.vertcat(sx, sy, sz, svx, svy, svz, sm)
        sym_su = ca.vertcat(sfx, sfy, sfz)
        self.dynamics_p = ca.Function('dynamics_eci_p', [sym_sx, sym_su, isp_sym, thrust_sym],
                                     [rates(isp_sym, thrust_sym)])
        isp_step = self.RK4(lambda state, control: self.dynamics_p(state, control, isp_sym, thrust_sym),
                            sym_sx, sym_su, sdt)
        self.dynamics_kp1_p = ca.Function(
            'dynamics_eci_kp1_p', [sym_sx, sym_su, sdt, isp_sym, thrust_sym], [isp_step])
        self.dynamics_kp1_isp = ca.Function(
            'dynamics_eci_kp1_isp', [sym_sx, sym_su, sdt, isp_sym],
            [self.dynamics_kp1_p(sym_sx, sym_su, sdt, isp_sym, 1)])
        isp_nominal = float(self.SecondStage_Vac_Isp)
        self.dynamics = ca.Function('dynamics_eci_scaled', [sym_sx, sym_su],
                                   [self.dynamics_p(sym_sx, sym_su, isp_nominal, 1)])
        self.dynamics_kp1 = ca.Function('dynamics_eci_kp1_scaled', [sym_sx, sym_su, sdt],
                                       [self.dynamics_kp1_p(sym_sx, sym_su, sdt, isp_nominal, 1)])
        self.ISP_calc = ca.Function('Isp_calc_scaled', [sym_sx, sym_su], [isp_nominal * efficiency])
        self.specific_acc_p = ca.Function('specific_acc_eci_p', [sym_sx, sym_su, thrust_sym],
                                         [thrust_sym * ca.sqrt(fx**2+fy**2+fz**2)/m])
        self.specific_acc_fun = ca.Function('Isp_calc_scaled', [sym_sx, sym_su],
                                           [self.specific_acc_p(sym_sx, sym_su, 1)])
# You can instantiate either class directly for use in your scaled optimization pipeline.
        self.local_to_eci()
    
    def local_to_eci(self):

        local_pos_m = ca.MX.sym('local_pos_m', 3)
        local_vel_mps = ca.MX.sym('local_vel_mps', 3)
        az = ca.MX.sym('az')

        # local origin in ECI:
        lat = np.deg2rad(self.LaunchLatitude)
        lon = np.deg2rad(self.LaunchLongitude)

        # local origin altitude
        R =  self.R0 / np.sqrt(1 - self.e**2 * ca.sin(lat)**2)

        # Local z already includes launch altitude, so the position origin is
        # on the reference surface, matching local_to_alt and the 2D dynamics.
        x = R * ca.cos(lat) * ca.cos(lon)
        y = R * ca.cos(lat) * ca.sin(lon)
        z = (1 - self.e**2) * R * ca.sin(lat)

        eci_origin =  ca.vertcat(x, y, z)
        # local origin velocity
        launch_alt = ca.MX.sym('launch_alt')
        launch_radius = R + launch_alt
        v_x = -self.omega_earth * launch_radius * ca.cos(lat) * ca.sin(lon)
        v_y = self.omega_earth * launch_radius * ca.cos(lat) * ca.cos(lon)
        v_z = 0.0
        origin_vel_eci = ca.vertcat(v_x, v_y, v_z)

        # Build local to ECI rotation matrix
        # Local Up (Z)
        z = ca.vertcat(ca.cos(lat) * ca.cos(lon), ca.cos(lat) * ca.sin(lon), ca.sin(lat))

        # Local North
        n = ca.vertcat(-ca.sin(lat) * ca.cos(lon), -ca.sin(lat) * ca.sin(lon), ca.cos(lat))

        # Local East
        e = ca.vertcat(-ca.sin(lon), ca.cos(lon), 0.0)

        # X-axis: along azimuth (from North and East)
        x = ca.cos(az) * n + ca.sin(az) * e

        # Y-axis: complete right-hand rule
        y = ca.vertcat(z[1]*x[2] - z[2]*x[1], z[2]*x[0] - z[0]*x[2], z[0]*x[1] - z[1]*x[0])

        # Build rotation matrix
        R_local_to_eci = ca.horzcat(x, y, z)

        # Transform local vectors
        local_pos_eci = R_local_to_eci @ local_pos_m
        local_vel_eci = R_local_to_eci @ local_vel_mps

        # Final ECI state
        pos_eci = eci_origin + local_pos_eci
        vel_eci = origin_vel_eci + local_vel_eci

        self.local_to_eci_p = ca.Function('local_to_eci_p', [local_pos_m, local_vel_mps, az, launch_alt], [pos_eci, vel_eci])
        pos_nominal, vel_nominal = self.local_to_eci_p(local_pos_m, local_vel_mps, az, self.LaunchAltitude)
        self.local_to_eci_func = ca.Function('local_to_eci', [local_pos_m, local_vel_mps, az], [pos_nominal, vel_nominal])

    def local_to_eci_calc(self, p, v, az):
        return self.local_to_eci_func(p, v, az)


@dataclass
class BoosterReturn_2D(VLType):
    def __init__(self,  atmosphere: Atm_Type.AtmosphereType, 
                        LV_Configuration: int, 
                        ScenarioDispersion: DispesrionFactorsType, 
                        N: int = 10, 
                        launch_site=None):
        super().__init__(atmosphere=atmosphere)

        self.ApplyVehicleConfiguration(LV_Configuration)
        self.ApplyLaunchSite(launch_site)
        self.ApplyScenarioDispersionToLV(ScenarioDispersion)

        self.N = N
        self.scaleX = [5e5, 1e5, 1e3, 1e3, 1e4]  # x, z, vx, vz, m
        self.scaleU = [self.FirstStage_SL_Thrust/3.0]  # Tfac - 3 engines out of 9
        self.scaleT = 100.0                     # dt

        # Scaled symbolic variables
        sx = ca.MX.sym('sx')
        sz = ca.MX.sym('sz')
        svx = ca.MX.sym('svx')
        svz = ca.MX.sym('svz')
        sm = ca.MX.sym('sm')
        sTfac = ca.MX.sym('sTfac')
        sdt = ca.MX.sym('sdt')

        sym_q = ca.vertcat(sx, sz, svx, svz, sm)
        sym_u = ca.vertcat(sTfac)
        self.nx = sym_q.size1()
        self.nu = sym_u.size1()

        # Unscale variables
        x = sx * self.scaleX[0]
        z = sz * self.scaleX[1]
        vx = svx * self.scaleX[2]
        vz = svz * self.scaleX[3]
        m = sm * self.scaleX[4]
        # booster drag, thrust, and specific impulse, each 1 at the built vehicle.
        return_p = ca.MX.sym('return_p', 3)
        Thrust = sTfac * self.scaleU[0] * return_p[1]

        Alt = ca.norm_2(ca.vertcat(x, self.R0 + z)) - self.R0
        rho = atmosphere.rho_fun(Alt) * ScenarioDispersion.AtmosphereDensity
        g = self.g0 * self.R0**2 / (x**2 + (self.R0 + z)**2)
        g_angle = ca.asin(x / (self.R0 + z))
        # Smooth the speed norm and add epsilon to keep retrograde thrust
        # and its derivatives finite at rest, including during landing.
        velocity_epsilon = 1e-1  # m/s
        speed = ca.sqrt(vx**2 + vz**2 + velocity_epsilon**2)
        thrust_speed = speed + velocity_epsilon
        drag_coefficient = 0.5 * rho * self.Sref * self.Booster_Cd0 * return_p[0]
        Fx = -drag_coefficient * speed * vx - Thrust * vx / thrust_speed
        Fz = -drag_coefficient * speed * vz - Thrust * vz / thrust_speed
        Isp = self.FirstStage_SL_Isp * return_p[2]

        dx = vx
        dz = vz
        dvx = Fx / m - g * ca.sin(g_angle)
        dvz = Fz / m - g * ca.cos(g_angle)
        dm = -Thrust / (Isp * self.g0)

        dqdt_scaled = ca.vertcat(
            dx / self.scaleX[0],
            dz / self.scaleX[1],
            dvx / self.scaleX[2],
            dvz / self.scaleX[3],
            dm / self.scaleX[4]) * self.scaleT

        sym_sx = ca.vertcat(sx, sz, svx, svz, sm)
        sym_su = ca.vertcat(sTfac)
        nominal_p = ca.DM.ones(3)
        self.dynamics_p = ca.Function('dynamics_return_p', [sym_sx, sym_su, return_p], [dqdt_scaled])

        def return_step(substeps):
            step = self.RK4(lambda state, control: self.dynamics_p(state, control, return_p),
                            sym_sx, sym_su, sdt, substeps)
            return ca.Function('dynamics_return_step', [sym_sx, sym_su, sdt, return_p], [step])

        self.dynamics_kp1_p = return_step(1)
        self.dynamics_kp1_M50_p = return_step(50)
        self.dynamics_kp1_M20_p = return_step(20)
        self.dynamics = ca.Function('dynamics_return_scaled', [sym_sx, sym_su],
                                   [self.dynamics_p(sym_sx, sym_su, nominal_p)])
        self.dynamics_kp1 = ca.Function('dynamics_return_kp1', [sym_sx, sym_su, sdt],
                                       [self.dynamics_kp1_p(sym_sx, sym_su, sdt, nominal_p)])
        self.dynamics_kp1_M50 = ca.Function('dynamics_return_kp1_M50', [sym_sx, sym_su, sdt],
                                           [self.dynamics_kp1_M50_p(sym_sx, sym_su, sdt, nominal_p)])
        self.dynamics_kp1_M20 = ca.Function('dynamics_return_kp1_M20', [sym_sx, sym_su, sdt],
                                           [self.dynamics_kp1_M20_p(sym_sx, sym_su, sdt, nominal_p)])
        self.dynamics_kp1_M10 = ca.Function('dynamics_return_kp1_M10', [sym_sx, sym_su, sdt],
                                           [return_step(10)(sym_sx, sym_su, sdt, nominal_p)])
        self.ISP_calc = ca.Function('Isp_return_scaled', [sym_sx, sym_su],
                                   [ca.substitute(Isp, return_p, nominal_p)])
        self.specific_acc_fun = ca.Function('Isp_calc_scaled', [sym_sx, sym_su],
                                           [ca.substitute(ca.sqrt(Fx**2+Fz**2)/m, return_p, nominal_p)])
        self.dynamic_pressure_p = ca.Function('dynamic_pressure_return_p', [sym_sx, return_p],
                                             [0.5 * rho * (vx**2 + vz**2)])
        self.dynamic_pressure_fun = ca.Function('dynamic_pressure_scaled', [sym_sx],
                                               [self.dynamic_pressure_p(sym_sx, nominal_p)])
        self.heat_flux_p = ca.Function('heat_flux_return_p', [sym_sx, return_p],
                                      [self.Booster_k_empirical * ca.sqrt(rho) * (speed**3 - 1e-9)])
        self.heat_flux_fun = ca.Function('heat_flux_scaled', [sym_sx],
                                        [self.heat_flux_p(sym_sx, nominal_p)])

@dataclass
class BoostBackBurn_2D(VLType):
    def __init__(self, ScenarioDispersion: DispesrionFactorsType, LV_Configuration: int, launch_site=None):
        super().__init__()

        self.ApplyVehicleConfiguration(LV_Configuration)
        self.ApplyLaunchSite(launch_site)
        self.ApplyScenarioDispersionToLV(ScenarioDispersion)

        self.scaleX = [1e5, 1e5, 1e3, 1e3, 3e4]  # x, z, vx, vz, m
        self.scaleU = [self.FirstStage_Vac_Thrust/3.0, self.FirstStage_Vac_Thrust/3.0]                 # Tx, Tz
        self.scaleT = 30.0                      # dt

        sx = ca.MX.sym('sx')
        sz = ca.MX.sym('sz')
        svx = ca.MX.sym('svx')
        svz = ca.MX.sym('svz')
        sm = ca.MX.sym('sm')
        sTx = ca.MX.sym('sTx')
        sTz = ca.MX.sym('sTz')
        sdt = ca.MX.sym('sdt')

        sym_q = ca.vertcat(sx, sz, svx, svz, sm)
        sym_u = ca.vertcat(sTx, sTz)
        self.nx = sym_q.size1()
        self.nu = sym_u.size1()

        x = sx * self.scaleX[0]
        z = sz * self.scaleX[1]
        vx = svx * self.scaleX[2]
        vz = svz * self.scaleX[3]
        m = sm * self.scaleX[4]
        boost_p = ca.MX.sym('boost_p', 2)
        Tx = sTx * self.scaleU[0] * boost_p[0]
        Tz = sTz * self.scaleU[1] * boost_p[0]

        g = self.g0 * self.R0**2 / (x**2 + (self.R0 + z)**2)
        g_angle = ca.asin(x / (self.R0 + z))
        Isp = self.FirstStage_Vac_Isp * boost_p[1]

        dx = vx
        dz = vz
        dvx = Tx / m - g * ca.sin(g_angle)
        dvz = Tz / m - g * ca.cos(g_angle)
        dm = -ca.sqrt(Tx**2 + Tz**2) / (Isp * self.g0)

        dqdt_scaled = ca.vertcat(
            dx / self.scaleX[0],
            dz / self.scaleX[1],
            dvx / self.scaleX[2],
            dvz / self.scaleX[3],
            dm / self.scaleX[4]) * self.scaleT

        sym_sx = ca.vertcat(sx, sz, svx, svz, sm)
        sym_su = ca.vertcat(sTx, sTz)
        nominal_p = ca.DM.ones(2)
        self.dynamics_p = ca.Function('dynamics_boostback_p', [sym_sx, sym_su, boost_p], [dqdt_scaled])
        self.dynamics_kp1_p = ca.Function(
            'dynamics_boostback_kp1_p', [sym_sx, sym_su, sdt, boost_p],
            [self.RK4(lambda state, control: self.dynamics_p(state, control, boost_p), sym_sx, sym_su, sdt)])
        self.dynamics_kp1_M20_p = ca.Function(
            'dynamics_boostback_kp1_M20_p', [sym_sx, sym_su, sdt, boost_p],
            [self.RK4(lambda state, control: self.dynamics_p(state, control, boost_p), sym_sx, sym_su, sdt, 20)])
        self.dynamics = ca.Function('dynamics_boostback_scaled', [sym_sx, sym_su],
                                   [self.dynamics_p(sym_sx, sym_su, nominal_p)])
        self.dynamics_kp1 = ca.Function('dynamics_boostback_kp1', [sym_sx, sym_su, sdt],
                                       [self.dynamics_kp1_p(sym_sx, sym_su, sdt, nominal_p)])
        self.dynamics_kp1_M20 = ca.Function('dynamics_boostback_kp1_M20', [sym_sx, sym_su, sdt],
                                           [self.dynamics_kp1_M20_p(sym_sx, sym_su, sdt, nominal_p)])
        self.ISP_calc = ca.Function('Isp_boostback_scaled', [sym_sx, sym_su],
                                   [ca.substitute(Isp, boost_p, nominal_p)])
        self.specific_acc_fun = ca.Function('Isp_calc_scaled', [sym_sx, sym_su],
                                           [ca.substitute(ca.sqrt(Tx**2+Tz**2)/m, boost_p, nominal_p)])
